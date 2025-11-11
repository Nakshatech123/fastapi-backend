# Point Cloud Classification with Cut Section - Implementation Guide

## Overview

This implementation provides a **MicroStation TerraScan-like cut section feature** for point cloud classification. The key innovation is that **cut section views remain static after classification**, ensuring consistent and accurate point classification workflows.

## Problem Solved

### The Issue
When classifying points in a cut section view, the view would change after classification, causing:
- Subsequent classifications to reference the wrong cut section
- Points not being classified as desired
- Confusion about which points are visible and selectable

### The Solution
- **Immutable Cut Section Views**: Once a cut section is created, its geometry (points, indices, view definition) never changes
- **Classification Updates Only Colors**: When you classify points, only the classification values update, not the view
- **Visible Points Always Classified**: The classification tools always work on the currently visible points in the cut section

## Architecture

### Core Components

1. **`point_cloud_utils.py`** - Point cloud data structures
   - `Point`: Individual point with x, y, z, classification, intensity, RGB
   - `PointCloudData`: Main point cloud container
   - `CutPlane`: Defines the cutting plane geometry
   - `BoundingBox`: 3D bounding box for selections
   - LAS/LAZ file I/O functions

2. **`cut_section.py`** - Cut section management
   - `CutSectionView`: Immutable cut section view with local coordinate system
   - `CutSectionManager`: Creates and manages multiple cut sections
   - View transformation matrices for rendering
   - Classification updates that preserve view geometry

3. **`classification_tools.py`** - Classification operations
   - `ClassificationTool`: Main classification interface
   - Multiple selection modes: box, polygon, circle, lasso
   - Undo/redo functionality
   - Statistics and reporting

4. **`point_cloud_api.py`** - FastAPI REST endpoints
   - Upload point cloud files
   - Create cut sections
   - Classify points
   - Get rendering data
   - Save classified point clouds

## Key Design Principles

### 1. Immutable Cut Section Views

```python
@dataclass
class CutSectionView:
    """
    Represents a cut section view with its own coordinate system
    This maintains the ORIGINAL cut plane definition and never changes after classification
    """
    id: str
    cut_plane: CutPlane  # NEVER CHANGES
    points: List[Point]  # NEVER CHANGES (except classification values)
    original_indices: List[int]  # NEVER CHANGES
```

**Why this matters:**
- The cut section is defined once when created
- The list of points in the cut section never changes
- Only the `classification` attribute of points updates
- The view geometry remains constant

### 2. Dual Point Storage

```python
# Original point cloud (main view)
self.point_cloud.points[original_index]

# Cut section view (references original)
cut_section.points[section_index]
cut_section.original_indices[section_index] -> original_index
```

**Why this matters:**
- Classifications update in BOTH the main point cloud and cut section
- Cut section points are copies with `original_index` tracking
- Changes propagate correctly between views

### 3. Local Coordinate System

```python
def transform_to_local(self, points: List[Point]) -> np.ndarray:
    """Transform points from world coordinates to local cut section coordinates"""
    # Uses view_matrix computed at creation time
    # This matrix NEVER changes
```

**Why this matters:**
- Cut section has its own 2D coordinate system
- Selections are made in local coordinates
- View matrix is computed once and never changes
- Rendering is consistent across classifications

## Workflow

### 1. Upload Point Cloud

```python
POST /api/pointcloud/upload
Content-Type: multipart/form-data

file: point_cloud.las
```

**Response:**
```json
{
  "session_id": "user@example.com_20251111_120000",
  "num_points": 1000000,
  "bounds": {
    "min_x": 0, "max_x": 100,
    "min_y": 0, "max_y": 100,
    "min_z": 0, "max_z": 50
  },
  "message": "Point cloud uploaded successfully"
}
```

### 2. Create Cut Section (from Top View)

```python
POST /api/pointcloud/create-cut-section

{
  "session_id": "user@example.com_20251111_120000",
  "start_point": [10.0, 20.0, 0.0],  # Start of cut line
  "end_point": [90.0, 80.0, 0.0],    # End of cut line
  "width": 2.0,                       # Thickness of cut section
  "height": null                      # null = use full Z range
}
```

**Response:**
```json
{
  "section_id": "uuid-1234-5678",
  "num_points": 50000,
  "bounds": {
    "min_x": -40, "max_x": 40,  # Local coordinates
    "min_y": 0, "max_y": 50,
    "min_z": -1, "max_z": 1
  },
  "cut_plane": {
    "origin": [50.0, 50.0, 25.0],
    "normal": [0.707, -0.707, 0.0],
    "width": 2.0,
    "length": 84.85,
    "height": 50.0
  },
  "message": "Cut section created successfully"
}
```

### 3. Get Cut Section Data for Rendering

```python
POST /api/pointcloud/get-section-data

{
  "session_id": "user@example.com_20251111_120000",
  "section_id": "uuid-1234-5678"
}
```

**Response:**
```json
{
  "section_id": "uuid-1234-5678",
  "points": [
    {
      "x": 10.5,  # Local coordinates
      "y": 25.3,
      "z": 0.1,
      "classification": 2,  # Ground
      "intensity": 150,
      "rgb": [165, 42, 42],
      "index": 0  # Index in cut section view
    },
    // ... more points
  ],
  "bounds": { /* local bounds */ },
  "cut_plane": { /* cut plane definition */ },
  "num_points": 50000
}
```

### 4. Classify Points in Cut Section

#### Box Selection

```python
POST /api/pointcloud/classify

{
  "session_id": "user@example.com_20251111_120000",
  "section_id": "uuid-1234-5678",  # If null, classifies in main view
  "selection_box": {
    "min_x": 10.0, "max_x": 20.0,  # Local coordinates
    "min_y": 0.0, "max_y": 10.0,
    "min_z": -0.5, "max_z": 0.5
  },
  "new_classification": 2,  # Ground
  "selection_mode": "box"
}
```

#### Polygon Selection

```python
POST /api/pointcloud/classify-polygon

{
  "session_id": "user@example.com_20251111_120000",
  "section_id": "uuid-1234-5678",
  "polygon_points": [
    [10.0, 5.0],
    [20.0, 5.0],
    [20.0, 15.0],
    [10.0, 15.0]
  ],
  "new_classification": 6,  # Building
  "z_range": [0.0, 50.0]  # Optional Z filtering
}
```

#### Circle Selection

```python
POST /api/pointcloud/classify-circle

{
  "session_id": "user@example.com_20251111_120000",
  "section_id": "uuid-1234-5678",
  "center": [15.0, 10.0],
  "radius": 5.0,
  "new_classification": 3,  # Low vegetation
  "z_range": null
}
```

**Response (all classification methods):**
```json
{
  "section_id": "uuid-1234-5678",
  "view": "cut_section",
  "num_points_classified": 1250,
  "original_indices": [100, 101, 102, ...],  # Indices in main point cloud
  "new_classification": 2,
  "classification_name": "GROUND"
}
```

### 5. Undo/Redo

```python
POST /api/pointcloud/undo-redo

{
  "session_id": "user@example.com_20251111_120000",
  "action": "undo"  # or "redo"
}
```

### 6. Get Statistics

```python
POST /api/pointcloud/statistics

{
  "session_id": "user@example.com_20251111_120000",
  "section_id": "uuid-1234-5678"  # null for main view stats
}
```

**Response:**
```json
{
  "total_points": 50000,
  "view": "cut_section",
  "section_id": "uuid-1234-5678",
  "statistics": [
    {
      "classification": 0,
      "name": "NEVER_CLASSIFIED",
      "count": 10000,
      "percentage": 20.0
    },
    {
      "classification": 2,
      "name": "GROUND",
      "count": 25000,
      "percentage": 50.0
    },
    // ... more classes
  ]
}
```

### 7. Save Classified Point Cloud

```python
POST /api/pointcloud/save

{
  "session_id": "user@example.com_20251111_120000",
  "output_path": "classified_output.las"
}
```

## Classification Codes (LAS Standard)

| Code | Name | Description | Color (RGB) |
|------|------|-------------|-------------|
| 0 | NEVER_CLASSIFIED | Never classified | Gray (128, 128, 128) |
| 1 | UNCLASSIFIED | Unclassified | Light Gray (200, 200, 200) |
| 2 | GROUND | Ground | Brown (165, 42, 42) |
| 3 | LOW_VEGETATION | Low vegetation | Light Green (144, 238, 144) |
| 4 | MEDIUM_VEGETATION | Medium vegetation | Forest Green (34, 139, 34) |
| 5 | HIGH_VEGETATION | High vegetation | Dark Green (0, 100, 0) |
| 6 | BUILDING | Building | Red (255, 0, 0) |
| 7 | LOW_POINT | Low point (noise) | Orange (255, 165, 0) |
| 9 | WATER | Water | Blue (0, 0, 255) |
| 10 | RAIL | Rail | Saddle Brown (139, 69, 19) |
| 11 | ROAD_SURFACE | Road surface | Dark Gray (64, 64, 64) |
| 13 | WIRE_GUARD | Wire guard | Yellow (255, 255, 0) |
| 14 | WIRE_CONDUCTOR | Wire conductor | Gold (255, 215, 0) |
| 15 | TRANSMISSION_TOWER | Transmission tower | Purple (128, 0, 128) |
| 17 | BRIDGE_DECK | Bridge deck | Pink (255, 192, 203) |
| 18 | HIGH_NOISE | High noise | Magenta (255, 0, 255) |

## Frontend Integration Example

```javascript
// 1. Upload point cloud
const formData = new FormData();
formData.append('file', lasFile);

const uploadResponse = await fetch('/api/pointcloud/upload', {
  method: 'POST',
  headers: { 'Authorization': `Bearer ${token}` },
  body: formData
});
const { session_id } = await uploadResponse.json();

// 2. User draws cut line in top view
// startPoint and endPoint are from user interaction
const cutSectionResponse = await fetch('/api/pointcloud/create-cut-section', {
  method: 'POST',
  headers: { 
    'Authorization': `Bearer ${token}`,
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({
    session_id,
    start_point: [startX, startY, 0],
    end_point: [endX, endY, 0],
    width: 2.0
  })
});
const { section_id } = await cutSectionResponse.json();

// 3. Get cut section data for rendering
const renderDataResponse = await fetch('/api/pointcloud/get-section-data', {
  method: 'POST',
  headers: { 
    'Authorization': `Bearer ${token}`,
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({ session_id, section_id })
});
const { points, bounds } = await renderDataResponse.json();

// 4. Render points in cut section view
// Use points array with local coordinates (x, y, z)
// Color points by classification using getClassificationColor()

// 5. User selects points (e.g., draws box)
const classifyResponse = await fetch('/api/pointcloud/classify', {
  method: 'POST',
  headers: { 
    'Authorization': `Bearer ${token}`,
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({
    session_id,
    section_id,
    selection_box: {
      min_x: selectionMinX,
      max_x: selectionMaxX,
      min_y: selectionMinY,
      max_y: selectionMaxY,
      min_z: selectionMinZ,
      max_z: selectionMaxZ
    },
    new_classification: 2,  // Ground
    selection_mode: 'box'
  })
});

// 6. Refresh rendering data (view geometry unchanged, only colors update)
const updatedDataResponse = await fetch('/api/pointcloud/get-section-data', {
  method: 'POST',
  headers: { 
    'Authorization': `Bearer ${token}`,
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({ session_id, section_id })
});
const { points: updatedPoints } = await updatedDataResponse.json();

// Re-render with updated classifications
// The points array has the same length and indices
// Only classification values have changed
```

## Installation

### 1. Install Dependencies

```bash
pip install numpy laspy scipy
```

Or use the provided requirements file:

```bash
pip install -r requirements_pointcloud.txt
```

### 2. Verify Installation

```bash
python -c "import numpy, laspy, scipy; print('Point cloud dependencies installed successfully')"
```

### 3. Start Server

```bash
python start_server.py
# or
uvicorn main:app --reload
```

### 4. Test API

```bash
# Get classification codes
curl http://localhost:8000/api/pointcloud/classification-codes

# Upload a point cloud (requires authentication)
curl -X POST http://localhost:8000/api/pointcloud/upload \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -F "file=@sample.las"
```

## Advanced Features

### Multiple Cut Sections

You can create multiple cut sections from the same point cloud:

```python
# Create first cut section
section1 = create_cut_section(start1, end1, width=2.0)

# Create second cut section
section2 = create_cut_section(start2, end2, width=2.0)

# Classify in section 1
classify(section_id=section1.id, ...)

# Classify in section 2
classify(section_id=section2.id, ...)

# Both sections remain independent and immutable
```

### Classification Propagation

When you classify points in a cut section:
1. The main point cloud is updated
2. The cut section view is updated
3. Any other cut sections containing those points are also updated
4. All views remain geometrically unchanged

### Memory Management

```python
# Close session when done
DELETE /api/pointcloud/sessions/{session_id}
```

This frees memory used by the point cloud and all cut sections.

## Troubleshooting

### Issue: Cut section view changes after classification

**Cause:** Using the wrong reference for subsequent classifications

**Solution:** Always use the same `section_id` and get fresh rendering data after each classification. The view geometry never changes, only classification values.

### Issue: Points not classified as expected

**Cause:** Selection coordinates in wrong coordinate system

**Solution:** Ensure selection boxes/polygons use **local coordinates** from the cut section view, not world coordinates.

### Issue: Classifications not visible in main view

**Cause:** Not refreshing the main view after classification

**Solution:** Classifications automatically propagate to the main point cloud. Refresh your main view rendering to see updates.

## Performance Considerations

- **Large Point Clouds**: For point clouds > 10M points, consider:
  - Spatial indexing (octree, k-d tree)
  - Level of detail (LOD) rendering
  - Progressive loading
  
- **Multiple Cut Sections**: Each cut section stores a copy of its points. Limit to 5-10 active sections.

- **Undo/Redo**: Undo stack stores classification states. Clear periodically for large datasets.

## Future Enhancements

1. **Spatial Indexing**: Add octree for faster point queries
2. **Batch Classification**: Classify multiple selections in one request
3. **Auto-Classification**: ML-based automatic classification
4. **3D Cut Sections**: Non-vertical cutting planes
5. **Point Cloud Filtering**: Filter by intensity, return number, etc.
6. **Export Formats**: Support for more formats (E57, PCD, PLY)

## Summary

This implementation provides a robust, TerraScan-like cut section feature with the critical property that **cut section views remain immutable after creation**. This ensures:

✅ Consistent classification workflows
✅ No confusion about which points are visible
✅ Accurate point selection and classification
✅ Proper synchronization between main view and cut sections
✅ Undo/redo functionality
✅ Multiple selection modes

The key insight is that **classification updates values, not geometry**, keeping the cut section view stable and predictable.
