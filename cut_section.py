"""
Cut Section Module for Point Cloud Classification
Handles cross-section extraction and view management
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import uuid
from datetime import datetime

from point_cloud_utils import (
    Point, PointCloudData, CutPlane, BoundingBox, 
    create_point_cloud_from_numpy
)


@dataclass
class CutSectionView:
    """
    Represents a cut section view with its own coordinate system
    This maintains the ORIGINAL cut plane definition and never changes after classification
    """
    id: str
    cut_plane: CutPlane
    points: List[Point]  # Points in the cut section
    original_indices: List[int]  # Indices in the original point cloud
    created_at: datetime = field(default_factory=datetime.now)
    
    # View transformation matrices (for rendering)
    view_matrix: Optional[np.ndarray] = None
    projection_matrix: Optional[np.ndarray] = None
    
    # Bounding box in local coordinate system
    local_bounds: Optional[BoundingBox] = None
    
    def __post_init__(self):
        """Initialize view matrices and local bounds"""
        self._compute_view_matrices()
        self._compute_local_bounds()
    
    def _compute_view_matrices(self):
        """
        Compute view transformation matrix to transform points to cut section coordinate system
        The cut section has its own 2D coordinate system aligned with the cutting plane
        """
        # Create coordinate system aligned with the cut plane
        normal = self.cut_plane.normal
        
        # Choose an arbitrary up vector (prefer Z-axis)
        if abs(normal[2]) < 0.9:
            up = np.array([0, 0, 1])
        else:
            up = np.array([1, 0, 0])
        
        # Right vector (perpendicular to normal and up)
        right = np.cross(up, normal)
        right = right / np.linalg.norm(right)
        
        # Recompute up vector (perpendicular to normal and right)
        up = np.cross(normal, right)
        up = up / np.linalg.norm(up)
        
        # View matrix transforms world coordinates to cut section coordinates
        # In cut section space: X = along the section, Y = up, Z = depth (normal direction)
        self.view_matrix = np.array([
            [right[0], right[1], right[2], -np.dot(right, self.cut_plane.origin)],
            [up[0], up[1], up[2], -np.dot(up, self.cut_plane.origin)],
            [normal[0], normal[1], normal[2], -np.dot(normal, self.cut_plane.origin)],
            [0, 0, 0, 1]
        ])
    
    def _compute_local_bounds(self):
        """Compute bounding box in local cut section coordinate system"""
        if not self.points:
            self.local_bounds = BoundingBox(0, 0, 0, 0, 0, 0)
            return
        
        # Transform points to local coordinate system
        local_coords = self.transform_to_local([p for p in self.points])
        
        xs = local_coords[:, 0]
        ys = local_coords[:, 1]
        zs = local_coords[:, 2]
        
        self.local_bounds = BoundingBox(
            min_x=float(np.min(xs)), max_x=float(np.max(xs)),
            min_y=float(np.min(ys)), max_y=float(np.max(ys)),
            min_z=float(np.min(zs)), max_z=float(np.max(zs))
        )
    
    def transform_to_local(self, points: List[Point]) -> np.ndarray:
        """
        Transform points from world coordinates to local cut section coordinates
        Returns (N, 3) array
        """
        world_coords = np.array([[p.x, p.y, p.z] for p in points])
        homogeneous = np.hstack([world_coords, np.ones((len(points), 1))])
        local_coords = (self.view_matrix @ homogeneous.T).T
        return local_coords[:, :3]
    
    def get_visible_points(self) -> List[Tuple[int, Point]]:
        """
        Get all visible points in this cut section view
        Returns list of (original_index, point) tuples
        """
        return list(zip(self.original_indices, self.points))
    
    def to_dict(self) -> Dict:
        """Serialize to dictionary for API responses"""
        return {
            'id': self.id,
            'cut_plane': self.cut_plane.to_dict(),
            'num_points': len(self.points),
            'original_indices': self.original_indices,
            'created_at': self.created_at.isoformat(),
            'local_bounds': self.local_bounds.to_dict() if self.local_bounds else None
        }


class CutSectionManager:
    """
    Manages cut sections and ensures proper classification behavior
    Key principle: Cut section views are IMMUTABLE after creation
    """
    
    def __init__(self, point_cloud: PointCloudData):
        self.point_cloud = point_cloud
        self.cut_sections: Dict[str, CutSectionView] = {}
        self.active_section_id: Optional[str] = None
    
    def create_cut_section(self, 
                          start_point: np.ndarray,
                          end_point: np.ndarray,
                          width: float,
                          height: Optional[float] = None) -> CutSectionView:
        """
        Create a new cut section from start to end point
        
        Args:
            start_point: (3,) array - starting point of the cut line
            end_point: (3,) array - ending point of the cut line
            width: Width (thickness) of the cut section
            height: Height of the cut section (if None, use full Z range)
        
        Returns:
            CutSectionView object
        """
        # Calculate cut plane parameters
        direction = end_point - start_point
        length = np.linalg.norm(direction)
        direction = direction / length
        
        # Normal vector perpendicular to the cut line (in XY plane)
        # This creates a vertical cut plane
        normal = np.array([-direction[1], direction[0], 0])
        if np.linalg.norm(normal) < 1e-6:
            # If cut line is vertical, use X-axis as normal
            normal = np.array([1, 0, 0])
        else:
            normal = normal / np.linalg.norm(normal)
        
        # Origin is the midpoint of the cut line
        origin = (start_point + end_point) / 2
        
        # Determine height
        if height is None:
            height = self.point_cloud.bounds.max_z - self.point_cloud.bounds.min_z
        
        # Create cut plane
        cut_plane = CutPlane(
            origin=origin,
            normal=normal,
            width=width,
            length=length,
            height=height
        )
        
        # Extract points within the cut section
        points, indices = self._extract_points_in_cut_section(cut_plane)
        
        # Create cut section view
        section_id = str(uuid.uuid4())
        cut_section = CutSectionView(
            id=section_id,
            cut_plane=cut_plane,
            points=points,
            original_indices=indices
        )
        
        # Store the cut section
        self.cut_sections[section_id] = cut_section
        self.active_section_id = section_id
        
        return cut_section
    
    def _extract_points_in_cut_section(self, cut_plane: CutPlane) -> Tuple[List[Point], List[int]]:
        """
        Extract points that fall within the cut section volume
        
        Returns:
            Tuple of (points_list, original_indices_list)
        """
        points_array = self.point_cloud.get_points_array()
        
        # Calculate distance from each point to the cutting plane
        # Distance = (point - origin) · normal
        vectors_to_points = points_array - cut_plane.origin
        distances = np.abs(np.dot(vectors_to_points, cut_plane.normal))
        
        # Points within half-width distance from the plane
        within_width = distances <= (cut_plane.width / 2)
        
        # Additional filtering: points within length and height bounds
        # Project points onto the plane's coordinate system
        # For simplicity, we'll use a bounding box approach
        
        # Get indices of points within the cut section
        indices = np.where(within_width)[0].tolist()
        
        # Create copies of points (to avoid modifying original)
        selected_points = []
        for idx in indices:
            original_point = self.point_cloud.points[idx]
            # Create a copy with the original index preserved
            point_copy = Point(
                x=original_point.x,
                y=original_point.y,
                z=original_point.z,
                classification=original_point.classification,
                intensity=original_point.intensity,
                return_number=original_point.return_number,
                number_of_returns=original_point.number_of_returns,
                rgb=original_point.rgb,
                original_index=idx  # Store original index
            )
            selected_points.append(point_copy)
        
        return selected_points, indices
    
    def get_active_section(self) -> Optional[CutSectionView]:
        """Get the currently active cut section"""
        if self.active_section_id:
            return self.cut_sections.get(self.active_section_id)
        return None
    
    def classify_points_in_section(self, 
                                   section_id: str,
                                   selection_box: BoundingBox,
                                   new_classification: int) -> Dict:
        """
        Classify points within a selection box in the cut section view
        
        CRITICAL: This method classifies based on VISIBLE points in the cut section,
        not based on the cut plane definition. The cut section view remains unchanged.
        
        Args:
            section_id: ID of the cut section
            selection_box: Bounding box in LOCAL cut section coordinates
            new_classification: New classification code
        
        Returns:
            Dictionary with classification results
        """
        cut_section = self.cut_sections.get(section_id)
        if not cut_section:
            raise ValueError(f"Cut section {section_id} not found")
        
        # Transform selection box to world coordinates if needed
        # For now, we'll work in local coordinates
        
        # Get points in local coordinate system
        local_coords = cut_section.transform_to_local(cut_section.points)
        
        # Find points within the selection box (in local coordinates)
        selected_mask = (
            (local_coords[:, 0] >= selection_box.min_x) & 
            (local_coords[:, 0] <= selection_box.max_x) &
            (local_coords[:, 1] >= selection_box.min_y) & 
            (local_coords[:, 1] <= selection_box.max_y) &
            (local_coords[:, 2] >= selection_box.min_z) & 
            (local_coords[:, 2] <= selection_box.max_z)
        )
        
        selected_indices = np.where(selected_mask)[0]
        
        # Get original indices in the full point cloud
        original_indices = [cut_section.original_indices[i] for i in selected_indices]
        
        # Update classifications in the ORIGINAL point cloud
        self.point_cloud.update_classifications(original_indices, new_classification)
        
        # IMPORTANT: Also update the classifications in the cut section view
        # This ensures the cut section view reflects the new classifications
        # BUT the view geometry (points, indices) remains unchanged
        for i in selected_indices:
            cut_section.points[i].classification = new_classification
        
        return {
            'section_id': section_id,
            'num_points_classified': len(original_indices),
            'original_indices': original_indices,
            'new_classification': new_classification,
            'classification_name': self._get_classification_name(new_classification)
        }
    
    def classify_points_by_indices(self,
                                   section_id: str,
                                   point_indices: List[int],
                                   new_classification: int) -> Dict:
        """
        Classify specific points by their indices in the cut section view
        
        Args:
            section_id: ID of the cut section
            point_indices: List of point indices in the cut section (not original indices)
            new_classification: New classification code
        
        Returns:
            Dictionary with classification results
        """
        cut_section = self.cut_sections.get(section_id)
        if not cut_section:
            raise ValueError(f"Cut section {section_id} not found")
        
        # Get original indices in the full point cloud
        original_indices = [cut_section.original_indices[i] for i in point_indices 
                          if 0 <= i < len(cut_section.points)]
        
        # Update classifications in the ORIGINAL point cloud
        self.point_cloud.update_classifications(original_indices, new_classification)
        
        # Update classifications in the cut section view
        for i in point_indices:
            if 0 <= i < len(cut_section.points):
                cut_section.points[i].classification = new_classification
        
        return {
            'section_id': section_id,
            'num_points_classified': len(original_indices),
            'original_indices': original_indices,
            'new_classification': new_classification,
            'classification_name': self._get_classification_name(new_classification)
        }
    
    def get_section_data_for_rendering(self, section_id: str) -> Dict:
        """
        Get cut section data formatted for rendering
        Returns points in local coordinate system with classifications
        """
        cut_section = self.cut_sections.get(section_id)
        if not cut_section:
            raise ValueError(f"Cut section {section_id} not found")
        
        # Get points in local coordinates
        local_coords = cut_section.transform_to_local(cut_section.points)
        
        # Prepare data for rendering
        points_data = []
        for i, point in enumerate(cut_section.points):
            points_data.append({
                'x': float(local_coords[i, 0]),
                'y': float(local_coords[i, 1]),
                'z': float(local_coords[i, 2]),
                'classification': point.classification,
                'intensity': point.intensity,
                'rgb': point.rgb,
                'index': i  # Index in cut section view
            })
        
        return {
            'section_id': section_id,
            'points': points_data,
            'bounds': cut_section.local_bounds.to_dict() if cut_section.local_bounds else None,
            'cut_plane': cut_section.cut_plane.to_dict(),
            'num_points': len(points_data)
        }
    
    def refresh_section_classifications(self, section_id: str):
        """
        Refresh classifications in the cut section from the main point cloud
        This is useful if classifications were updated elsewhere
        """
        cut_section = self.cut_sections.get(section_id)
        if not cut_section:
            raise ValueError(f"Cut section {section_id} not found")
        
        # Update classifications from the original point cloud
        for i, original_idx in enumerate(cut_section.original_indices):
            cut_section.points[i].classification = self.point_cloud.points[original_idx].classification
    
    def delete_section(self, section_id: str):
        """Delete a cut section"""
        if section_id in self.cut_sections:
            del self.cut_sections[section_id]
            if self.active_section_id == section_id:
                self.active_section_id = None
    
    def _get_classification_name(self, classification: int) -> str:
        """Get human-readable name for classification code"""
        from point_cloud_utils import PointClass
        try:
            return PointClass(classification).name
        except ValueError:
            return f"CLASS_{classification}"
    
    def get_all_sections(self) -> List[Dict]:
        """Get information about all cut sections"""
        return [section.to_dict() for section in self.cut_sections.values()]
