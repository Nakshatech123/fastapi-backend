"""
Point Cloud Utilities for handling LAS/LAZ files and point cloud operations
"""
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from enum import IntEnum
import json


class PointClass(IntEnum):
    """Standard LAS classification codes"""
    NEVER_CLASSIFIED = 0
    UNCLASSIFIED = 1
    GROUND = 2
    LOW_VEGETATION = 3
    MEDIUM_VEGETATION = 4
    HIGH_VEGETATION = 5
    BUILDING = 6
    LOW_POINT = 7
    WATER = 9
    RAIL = 10
    ROAD_SURFACE = 11
    WIRE_GUARD = 13
    WIRE_CONDUCTOR = 14
    TRANSMISSION_TOWER = 15
    WIRE_STRUCTURE_CONNECTOR = 16
    BRIDGE_DECK = 17
    HIGH_NOISE = 18


@dataclass
class Point:
    """Represents a single point in the point cloud"""
    x: float
    y: float
    z: float
    classification: int = PointClass.UNCLASSIFIED
    intensity: int = 0
    return_number: int = 1
    number_of_returns: int = 1
    rgb: Optional[Tuple[int, int, int]] = None
    original_index: int = -1  # Track original index in full point cloud


@dataclass
class BoundingBox:
    """3D Bounding box"""
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float
    
    def contains(self, point: Point) -> bool:
        """Check if point is inside bounding box"""
        return (self.min_x <= point.x <= self.max_x and
                self.min_y <= point.y <= self.max_y and
                self.min_z <= point.z <= self.max_z)
    
    def to_dict(self) -> Dict:
        return {
            'min_x': self.min_x, 'max_x': self.max_x,
            'min_y': self.min_y, 'max_y': self.max_y,
            'min_z': self.min_z, 'max_z': self.max_z
        }


@dataclass
class CutPlane:
    """Defines a cutting plane for cross-section"""
    origin: np.ndarray  # Point on the plane (3D)
    normal: np.ndarray  # Normal vector of the plane (3D, normalized)
    width: float  # Width of the cut section (thickness)
    length: float  # Length along the plane
    height: float  # Height of the cut section
    
    def __post_init__(self):
        """Normalize the normal vector"""
        self.normal = self.normal / np.linalg.norm(self.normal)
    
    def to_dict(self) -> Dict:
        return {
            'origin': self.origin.tolist(),
            'normal': self.normal.tolist(),
            'width': self.width,
            'length': self.length,
            'height': self.height
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'CutPlane':
        return cls(
            origin=np.array(data['origin']),
            normal=np.array(data['normal']),
            width=data['width'],
            length=data['length'],
            height=data['height']
        )


class PointCloudData:
    """Main point cloud data structure"""
    
    def __init__(self, points: List[Point], metadata: Optional[Dict] = None):
        self.points = points
        self.metadata = metadata or {}
        self._compute_bounds()
    
    def _compute_bounds(self):
        """Compute bounding box of the point cloud"""
        if not self.points:
            self.bounds = BoundingBox(0, 0, 0, 0, 0, 0)
            return
        
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        zs = [p.z for p in self.points]
        
        self.bounds = BoundingBox(
            min_x=min(xs), max_x=max(xs),
            min_y=min(ys), max_y=max(ys),
            min_z=min(zs), max_z=max(zs)
        )
    
    def get_points_array(self) -> np.ndarray:
        """Get points as numpy array (N x 3)"""
        return np.array([[p.x, p.y, p.z] for p in self.points])
    
    def get_classifications_array(self) -> np.ndarray:
        """Get classifications as numpy array"""
        return np.array([p.classification for p in self.points])
    
    def update_classifications(self, indices: List[int], new_class: int):
        """Update classifications for specific point indices"""
        for idx in indices:
            if 0 <= idx < len(self.points):
                self.points[idx].classification = new_class
    
    def get_points_by_class(self, classification: int) -> List[Point]:
        """Get all points with specific classification"""
        return [p for p in self.points if p.classification == classification]
    
    def to_dict(self) -> Dict:
        """Serialize to dictionary"""
        return {
            'num_points': len(self.points),
            'bounds': self.bounds.to_dict(),
            'metadata': self.metadata
        }


def load_point_cloud_from_las(file_path: str) -> PointCloudData:
    """
    Load point cloud from LAS/LAZ file
    Requires laspy library
    """
    try:
        import laspy
    except ImportError:
        raise ImportError("laspy library is required. Install with: pip install laspy")
    
    las = laspy.read(file_path)
    
    points = []
    for i in range(len(las.x)):
        point = Point(
            x=float(las.x[i]),
            y=float(las.y[i]),
            z=float(las.z[i]),
            classification=int(las.classification[i]) if hasattr(las, 'classification') else PointClass.UNCLASSIFIED,
            intensity=int(las.intensity[i]) if hasattr(las, 'intensity') else 0,
            original_index=i
        )
        
        # Add RGB if available
        if hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue'):
            point.rgb = (int(las.red[i]), int(las.green[i]), int(las.blue[i]))
        
        points.append(point)
    
    metadata = {
        'file_path': file_path,
        'point_format': las.point_format.id,
        'version': f"{las.header.version.major}.{las.header.version.minor}",
        'scale': [las.header.x_scale, las.header.y_scale, las.header.z_scale],
        'offset': [las.header.x_offset, las.header.y_offset, las.header.z_offset]
    }
    
    return PointCloudData(points, metadata)


def save_point_cloud_to_las(point_cloud: PointCloudData, file_path: str):
    """
    Save point cloud to LAS file
    """
    try:
        import laspy
    except ImportError:
        raise ImportError("laspy library is required. Install with: pip install laspy")
    
    # Create header
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.offsets = point_cloud.metadata.get('offset', [0, 0, 0])
    header.scales = point_cloud.metadata.get('scale', [0.01, 0.01, 0.01])
    
    # Create LAS data
    las = laspy.LasData(header)
    
    # Set coordinates
    las.x = np.array([p.x for p in point_cloud.points])
    las.y = np.array([p.y for p in point_cloud.points])
    las.z = np.array([p.z for p in point_cloud.points])
    
    # Set classifications
    las.classification = np.array([p.classification for p in point_cloud.points])
    
    # Set intensity
    las.intensity = np.array([p.intensity for p in point_cloud.points])
    
    # Set RGB if available
    if point_cloud.points[0].rgb is not None:
        las.red = np.array([p.rgb[0] for p in point_cloud.points])
        las.green = np.array([p.rgb[1] for p in point_cloud.points])
        las.blue = np.array([p.rgb[2] for p in point_cloud.points])
    
    las.write(file_path)


def create_point_cloud_from_numpy(coords: np.ndarray, 
                                   classifications: Optional[np.ndarray] = None,
                                   intensities: Optional[np.ndarray] = None,
                                   rgb: Optional[np.ndarray] = None) -> PointCloudData:
    """
    Create point cloud from numpy arrays
    
    Args:
        coords: (N, 3) array of x, y, z coordinates
        classifications: (N,) array of classification values
        intensities: (N,) array of intensity values
        rgb: (N, 3) array of RGB values
    """
    points = []
    n_points = coords.shape[0]
    
    for i in range(n_points):
        point = Point(
            x=float(coords[i, 0]),
            y=float(coords[i, 1]),
            z=float(coords[i, 2]),
            classification=int(classifications[i]) if classifications is not None else PointClass.UNCLASSIFIED,
            intensity=int(intensities[i]) if intensities is not None else 0,
            rgb=tuple(rgb[i]) if rgb is not None else None,
            original_index=i
        )
        points.append(point)
    
    return PointCloudData(points)


def get_classification_color(classification: int) -> Tuple[int, int, int]:
    """Get RGB color for classification code"""
    color_map = {
        PointClass.NEVER_CLASSIFIED: (128, 128, 128),  # Gray
        PointClass.UNCLASSIFIED: (200, 200, 200),      # Light gray
        PointClass.GROUND: (165, 42, 42),               # Brown
        PointClass.LOW_VEGETATION: (144, 238, 144),     # Light green
        PointClass.MEDIUM_VEGETATION: (34, 139, 34),    # Forest green
        PointClass.HIGH_VEGETATION: (0, 100, 0),        # Dark green
        PointClass.BUILDING: (255, 0, 0),               # Red
        PointClass.LOW_POINT: (255, 165, 0),            # Orange
        PointClass.WATER: (0, 0, 255),                  # Blue
        PointClass.RAIL: (139, 69, 19),                 # Saddle brown
        PointClass.ROAD_SURFACE: (64, 64, 64),          # Dark gray
        PointClass.WIRE_GUARD: (255, 255, 0),           # Yellow
        PointClass.WIRE_CONDUCTOR: (255, 215, 0),       # Gold
        PointClass.TRANSMISSION_TOWER: (128, 0, 128),   # Purple
        PointClass.BRIDGE_DECK: (255, 192, 203),        # Pink
        PointClass.HIGH_NOISE: (255, 0, 255),           # Magenta
    }
    return color_map.get(classification, (128, 128, 128))
