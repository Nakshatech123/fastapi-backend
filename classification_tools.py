"""
Classification Tools for Point Cloud
Provides various selection and classification methods
"""
import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from enum import Enum

from point_cloud_utils import Point, PointCloudData, BoundingBox
from cut_section import CutSectionManager, CutSectionView


class SelectionMode(str, Enum):
    """Selection modes for classification"""
    BOX = "box"  # Rectangular box selection
    POLYGON = "polygon"  # Polygon selection
    CIRCLE = "circle"  # Circular selection
    LASSO = "lasso"  # Free-form lasso selection
    PAINT = "paint"  # Paint brush selection


class ClassificationTool:
    """
    Main classification tool that works with both main view and cut sections
    """
    
    def __init__(self, point_cloud: PointCloudData):
        self.point_cloud = point_cloud
        self.cut_section_manager = CutSectionManager(point_cloud)
        self.selection_history: List[Dict] = []
        self.undo_stack: List[Dict] = []
        self.redo_stack: List[Dict] = []
    
    def create_cut_section(self, 
                          start_point: np.ndarray,
                          end_point: np.ndarray,
                          width: float,
                          height: Optional[float] = None) -> CutSectionView:
        """
        Create a new cut section
        This is the entry point for creating cross-sections from the top view
        """
        return self.cut_section_manager.create_cut_section(
            start_point, end_point, width, height
        )
    
    def classify_in_main_view(self,
                             selection_box: BoundingBox,
                             new_classification: int,
                             selection_mode: SelectionMode = SelectionMode.BOX) -> Dict:
        """
        Classify points in the main view (not in cut section)
        """
        # Find points within the selection box
        selected_indices = []
        for i, point in enumerate(self.point_cloud.points):
            if selection_box.contains(point):
                selected_indices.append(i)
        
        # Store current state for undo
        self._store_undo_state(selected_indices)
        
        # Update classifications
        self.point_cloud.update_classifications(selected_indices, new_classification)
        
        # Update any active cut sections that contain these points
        self._update_cut_sections_after_classification(selected_indices)
        
        return {
            'view': 'main',
            'num_points_classified': len(selected_indices),
            'indices': selected_indices,
            'new_classification': new_classification
        }
    
    def classify_in_cut_section(self,
                               section_id: str,
                               selection_box: BoundingBox,
                               new_classification: int,
                               selection_mode: SelectionMode = SelectionMode.BOX) -> Dict:
        """
        Classify points in a cut section view
        
        CRITICAL BEHAVIOR:
        - Classifies only the VISIBLE points in the current cut section view
        - The cut section view geometry DOES NOT CHANGE after classification
        - Only the classification colors update
        - Subsequent classifications work on the same visible points
        """
        # Store current state for undo
        cut_section = self.cut_section_manager.cut_sections.get(section_id)
        if cut_section:
            self._store_undo_state([p.original_index for p in cut_section.points])
        
        # Perform classification
        result = self.cut_section_manager.classify_points_in_section(
            section_id, selection_box, new_classification
        )
        
        result['view'] = 'cut_section'
        return result
    
    def classify_by_polygon(self,
                           section_id: Optional[str],
                           polygon_points: List[Tuple[float, float]],
                           new_classification: int,
                           z_range: Optional[Tuple[float, float]] = None) -> Dict:
        """
        Classify points within a polygon selection
        Works in both main view and cut section view
        
        Args:
            section_id: If provided, classify in cut section; otherwise in main view
            polygon_points: List of (x, y) points defining the polygon
            new_classification: New classification code
            z_range: Optional (min_z, max_z) range for filtering
        """
        if section_id:
            return self._classify_polygon_in_section(
                section_id, polygon_points, new_classification, z_range
            )
        else:
            return self._classify_polygon_in_main_view(
                polygon_points, new_classification, z_range
            )
    
    def _classify_polygon_in_section(self,
                                    section_id: str,
                                    polygon_points: List[Tuple[float, float]],
                                    new_classification: int,
                                    z_range: Optional[Tuple[float, float]] = None) -> Dict:
        """Classify points within polygon in cut section view"""
        cut_section = self.cut_section_manager.cut_sections.get(section_id)
        if not cut_section:
            raise ValueError(f"Cut section {section_id} not found")
        
        # Get points in local coordinates
        local_coords = cut_section.transform_to_local(cut_section.points)
        
        # Check which points are inside the polygon
        polygon = np.array(polygon_points)
        selected_indices = []
        
        for i, coord in enumerate(local_coords):
            if self._point_in_polygon(coord[:2], polygon):
                # Check z-range if provided
                if z_range is None or (z_range[0] <= coord[2] <= z_range[1]):
                    selected_indices.append(i)
        
        # Store undo state
        original_indices = [cut_section.original_indices[i] for i in selected_indices]
        self._store_undo_state(original_indices)
        
        # Classify points
        result = self.cut_section_manager.classify_points_by_indices(
            section_id, selected_indices, new_classification
        )
        
        result['view'] = 'cut_section'
        result['selection_mode'] = 'polygon'
        return result
    
    def _classify_polygon_in_main_view(self,
                                      polygon_points: List[Tuple[float, float]],
                                      new_classification: int,
                                      z_range: Optional[Tuple[float, float]] = None) -> Dict:
        """Classify points within polygon in main view"""
        polygon = np.array(polygon_points)
        selected_indices = []
        
        for i, point in enumerate(self.point_cloud.points):
            if self._point_in_polygon([point.x, point.y], polygon):
                if z_range is None or (z_range[0] <= point.z <= z_range[1]):
                    selected_indices.append(i)
        
        # Store undo state
        self._store_undo_state(selected_indices)
        
        # Update classifications
        self.point_cloud.update_classifications(selected_indices, new_classification)
        
        # Update cut sections
        self._update_cut_sections_after_classification(selected_indices)
        
        return {
            'view': 'main',
            'selection_mode': 'polygon',
            'num_points_classified': len(selected_indices),
            'indices': selected_indices,
            'new_classification': new_classification
        }
    
    def classify_by_circle(self,
                          section_id: Optional[str],
                          center: Tuple[float, float],
                          radius: float,
                          new_classification: int,
                          z_range: Optional[Tuple[float, float]] = None) -> Dict:
        """
        Classify points within a circular selection
        """
        if section_id:
            return self._classify_circle_in_section(
                section_id, center, radius, new_classification, z_range
            )
        else:
            return self._classify_circle_in_main_view(
                center, radius, new_classification, z_range
            )
    
    def _classify_circle_in_section(self,
                                   section_id: str,
                                   center: Tuple[float, float],
                                   radius: float,
                                   new_classification: int,
                                   z_range: Optional[Tuple[float, float]] = None) -> Dict:
        """Classify points within circle in cut section view"""
        cut_section = self.cut_section_manager.cut_sections.get(section_id)
        if not cut_section:
            raise ValueError(f"Cut section {section_id} not found")
        
        # Get points in local coordinates
        local_coords = cut_section.transform_to_local(cut_section.points)
        
        # Calculate distances from center
        center_array = np.array(center)
        distances = np.linalg.norm(local_coords[:, :2] - center_array, axis=1)
        
        # Find points within radius
        within_radius = distances <= radius
        
        # Apply z-range filter if provided
        if z_range is not None:
            within_z = (local_coords[:, 2] >= z_range[0]) & (local_coords[:, 2] <= z_range[1])
            selected_mask = within_radius & within_z
        else:
            selected_mask = within_radius
        
        selected_indices = np.where(selected_mask)[0].tolist()
        
        # Store undo state
        original_indices = [cut_section.original_indices[i] for i in selected_indices]
        self._store_undo_state(original_indices)
        
        # Classify points
        result = self.cut_section_manager.classify_points_by_indices(
            section_id, selected_indices, new_classification
        )
        
        result['view'] = 'cut_section'
        result['selection_mode'] = 'circle'
        return result
    
    def _classify_circle_in_main_view(self,
                                     center: Tuple[float, float],
                                     radius: float,
                                     new_classification: int,
                                     z_range: Optional[Tuple[float, float]] = None) -> Dict:
        """Classify points within circle in main view"""
        center_array = np.array(center)
        selected_indices = []
        
        for i, point in enumerate(self.point_cloud.points):
            point_2d = np.array([point.x, point.y])
            distance = np.linalg.norm(point_2d - center_array)
            
            if distance <= radius:
                if z_range is None or (z_range[0] <= point.z <= z_range[1]):
                    selected_indices.append(i)
        
        # Store undo state
        self._store_undo_state(selected_indices)
        
        # Update classifications
        self.point_cloud.update_classifications(selected_indices, new_classification)
        
        # Update cut sections
        self._update_cut_sections_after_classification(selected_indices)
        
        return {
            'view': 'main',
            'selection_mode': 'circle',
            'num_points_classified': len(selected_indices),
            'indices': selected_indices,
            'new_classification': new_classification
        }
    
    def _point_in_polygon(self, point: np.ndarray, polygon: np.ndarray) -> bool:
        """
        Check if a point is inside a polygon using ray casting algorithm
        
        Args:
            point: (2,) array [x, y]
            polygon: (N, 2) array of polygon vertices
        """
        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def _store_undo_state(self, indices: List[int]):
        """Store current classifications for undo"""
        undo_data = {
            'indices': indices,
            'classifications': [self.point_cloud.points[i].classification for i in indices]
        }
        self.undo_stack.append(undo_data)
        # Clear redo stack when new action is performed
        self.redo_stack.clear()
    
    def undo(self) -> Optional[Dict]:
        """Undo last classification"""
        if not self.undo_stack:
            return None
        
        undo_data = self.undo_stack.pop()
        
        # Store current state for redo
        redo_data = {
            'indices': undo_data['indices'],
            'classifications': [self.point_cloud.points[i].classification 
                              for i in undo_data['indices']]
        }
        self.redo_stack.append(redo_data)
        
        # Restore previous classifications
        for idx, classification in zip(undo_data['indices'], undo_data['classifications']):
            self.point_cloud.points[idx].classification = classification
        
        # Update cut sections
        self._update_cut_sections_after_classification(undo_data['indices'])
        
        return {
            'action': 'undo',
            'num_points_restored': len(undo_data['indices'])
        }
    
    def redo(self) -> Optional[Dict]:
        """Redo last undone classification"""
        if not self.redo_stack:
            return None
        
        redo_data = self.redo_stack.pop()
        
        # Store current state for undo
        undo_data = {
            'indices': redo_data['indices'],
            'classifications': [self.point_cloud.points[i].classification 
                              for i in redo_data['indices']]
        }
        self.undo_stack.append(undo_data)
        
        # Restore redo classifications
        for idx, classification in zip(redo_data['indices'], redo_data['classifications']):
            self.point_cloud.points[idx].classification = classification
        
        # Update cut sections
        self._update_cut_sections_after_classification(redo_data['indices'])
        
        return {
            'action': 'redo',
            'num_points_restored': len(redo_data['indices'])
        }
    
    def _update_cut_sections_after_classification(self, modified_indices: List[int]):
        """
        Update cut sections after classifications are changed in main view
        This ensures cut sections reflect the updated classifications
        """
        for section in self.cut_section_manager.cut_sections.values():
            # Check which points in the cut section were modified
            for i, original_idx in enumerate(section.original_indices):
                if original_idx in modified_indices:
                    # Update classification in cut section
                    section.points[i].classification = self.point_cloud.points[original_idx].classification
    
    def get_classification_statistics(self, section_id: Optional[str] = None) -> Dict:
        """
        Get statistics about classifications
        
        Args:
            section_id: If provided, get stats for cut section; otherwise for main view
        """
        if section_id:
            cut_section = self.cut_section_manager.cut_sections.get(section_id)
            if not cut_section:
                raise ValueError(f"Cut section {section_id} not found")
            points = cut_section.points
        else:
            points = self.point_cloud.points
        
        # Count points by classification
        class_counts = {}
        for point in points:
            class_counts[point.classification] = class_counts.get(point.classification, 0) + 1
        
        # Convert to list of dicts with names
        stats = []
        for classification, count in sorted(class_counts.items()):
            stats.append({
                'classification': classification,
                'name': self.cut_section_manager._get_classification_name(classification),
                'count': count,
                'percentage': (count / len(points)) * 100
            })
        
        return {
            'total_points': len(points),
            'view': 'cut_section' if section_id else 'main',
            'section_id': section_id,
            'statistics': stats
        }
