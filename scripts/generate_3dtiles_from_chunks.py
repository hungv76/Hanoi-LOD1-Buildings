import os
import json
import numpy as np
import math
import shutil
import glob
from pathlib import Path
import geopandas as gpd
import pyproj
from pygltflib import GLTF2, Scene, Node, Mesh, Primitive, Buffer, BufferView, Accessor, Attributes, Material, PbrMetallicRoughness
from earcut.earcut import earcut

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, "../data/legacy_viewer_data/full_coverage")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "../data/outputs/tileset_v2")

# Helper: WGS84 Ellipsoid constants
a = 6378137.0
b = 6356752.31424518

def geodetic_to_ecef(lon, lat, h):
    # Convert to radians
    lam = math.radians(lon)
    phi = math.radians(lat)
    
    e2 = 1 - (b**2 / a**2)
    N = a / math.sqrt(1 - e2 * math.sin(phi)**2)
    
    X = (N + h) * math.cos(phi) * math.cos(lam)
    Y = (N + h) * math.cos(phi) * math.sin(lam)
    Z = (N * (1 - e2) + h) * math.sin(phi)
    return np.array([X, Y, Z])

def create_glb_tile(gdf_tile, tile_filename, local_proj, tile_center_ecef):
    positions = []
    normals = []
    indices = []
    # building_heights = [] # Not needed for styling per user request (white clay)
    current_index = 0
    
    for _, row in gdf_tile.iterrows():
        geom = row.geometry
        try:
            height = float(row['height']) if 'height' in row and row['height'] is not None else 10.0
        except (ValueError, TypeError):
            height = 10.0
            
        try:
            min_height = float(row['min_height']) if 'min_height' in row and row['min_height'] is not None else 0.0
        except (ValueError, TypeError):
            min_height = 0.0
        
        if geom.geom_type == 'Polygon':
            polys = [geom]
        elif geom.geom_type == 'MultiPolygon':
            polys = geom.geoms
        else:
            continue
            
        for poly in polys:
            coords = list(poly.exterior.coords)
            if len(coords) < 3: continue
            
            # 1. Project to Local Tangent Plane (ENU) JUST for Triangulation
            enu_coords = [local_proj(x, y) for x, y in coords[:-1]] 
            
            flat_input = []
            for e, n in enu_coords:
                flat_input.extend([e, n])
            
            try:
                triangles = earcut(flat_input, dim=2)
            except Exception:
                continue

            n_verts = len(coords) - 1
            
            # 2. Calculate Actual 3D Geometry (ECEF Deltas)
            ecef_top = []
            ecef_bottom = []
            
            for lon, lat in coords[:-1]:
                p_top = geodetic_to_ecef(lon, lat, height)
                p_bot = geodetic_to_ecef(lon, lat, min_height)
                
                # Delta relative to tile center
                d_top = p_top - tile_center_ecef
                d_bot = p_bot - tile_center_ecef
                
                ecef_top.append(d_top)
                ecef_bottom.append(d_bot)
            
            # --- Rooftop ---
            r_normal = [0.0, 1.0, 0.0] # Y-up in GLTF is Up
            
            roof_indices_map = {}
            for i, p in enumerate(ecef_top):
                # Pos (Inverse Y-Up -> Z-Up conversion happens here: x, z, -y)
                dx, dy, dz = p[0], p[1], p[2]
                positions.append([dx, dz, -dy]) 
                normals.append(r_normal)
                roof_indices_map[i] = current_index + i
            
            # Add Roof Triangles
            for i in range(0, len(triangles), 3):
                indices.extend([
                    roof_indices_map[triangles[i]],
                    roof_indices_map[triangles[i+1]],
                    roof_indices_map[triangles[i+2]]
                ])

            current_index += n_verts
            
            # --- Walls ---
            for i in range(n_verts):
                j = (i + 1) % n_verts
                
                e1, n1 = enu_coords[i]
                e2, n2 = enu_coords[j]
                
                # Wall Normal
                vx, vy = e2-e1, n2-n1
                L = math.sqrt(vx*vx + vy*vy)
                if L > 0:
                    nx, ny = vy/L, -vx/L
                else:
                    nx, ny = 0, 1
                    
                w_normal = [nx, 0.0, -ny]
                
                tl = ecef_top[i]
                tr = ecef_top[j]
                br = ecef_bottom[j]
                bl = ecef_bottom[i]
                
                # Append 4 vertices
                positions.append([tl[0], tl[2], -tl[1]])
                normals.append(w_normal)
                
                positions.append([tr[0], tr[2], -tr[1]])
                normals.append(w_normal)
                
                positions.append([br[0], br[2], -br[1]])
                normals.append(w_normal)
                
                positions.append([bl[0], bl[2], -bl[1]])
                normals.append(w_normal)
                
                idx = current_index
                indices.extend([idx, idx+3, idx+1])
                indices.extend([idx+1, idx+3, idx+2])
                
                current_index += 4

    if not positions:
        return False

    # Binary Data Generation
    pos_bin = np.array(positions, dtype="float32").tobytes()
    norm_bin = np.array(normals, dtype="float32").tobytes()
    ind_bin = np.array(indices, dtype="uint32").tobytes()
    
    buffer_blob = pos_bin + norm_bin + ind_bin
    
    len_pos = len(pos_bin)
    len_norm = len(norm_bin)
    len_ind = len(ind_bin)
    
    # Material (White Clay)
    material = Material(
        pbrMetallicRoughness=PbrMetallicRoughness(
            baseColorFactor=[0.9, 0.9, 0.9, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.8
        ),
        doubleSided=True
    )
    
    gltf = GLTF2(
        scene=0, scenes=[Scene(nodes=[0])], nodes=[Node(mesh=0)],
        meshes=[Mesh(
            primitives=[Primitive(
                attributes=Attributes(POSITION=0, NORMAL=1),
                indices=2,
                material=0
            )]
        )],
        materials=[material],
        buffers=[Buffer(byteLength=len(buffer_blob), uri=None)],
        bufferViews=[
            BufferView(buffer=0, byteOffset=0, byteLength=len_pos, target=34962), # POS
            BufferView(buffer=0, byteOffset=len_pos, byteLength=len_norm, target=34962), # NORM
            BufferView(buffer=0, byteOffset=len_pos+len_norm, byteLength=len_ind, target=34963) # IND
        ],
        accessors=[
            Accessor(bufferView=0, componentType=5126, count=len(positions), type="VEC3", min=np.min(positions, axis=0).tolist(), max=np.max(positions, axis=0).tolist()),
            Accessor(bufferView=1, componentType=5126, count=len(normals), type="VEC3"),
            Accessor(bufferView=2, componentType=5125, count=len(indices), type="SCALAR")
        ]
    )
    
    gltf.set_binary_blob(buffer_blob)
    gltf.save(tile_filename)
    return True

def create_tileset():
    print(f"Reading chunks from {INPUT_DIR}...")
    chunk_files = glob.glob(os.path.join(INPUT_DIR, "chunk_*.geojson"))
    
    if not chunk_files:
        print("No chunk files found!")
        return

    if os.path.exists(OUTPUT_DIR): shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    tiles = []
    
    # Track global bounds
    global_xmin, global_ymin, global_xmax, global_ymax = 180, 90, -180, -90
    
    for chunk_file in chunk_files:
        filename = os.path.basename(chunk_file)
        # chunk_0_0.geojson -> tile_0_0.glb
        tile_name = filename.replace("chunk", "tile").replace(".geojson", ".glb")
        
        print(f"Processing {filename}...")
        gdf = gpd.read_file(chunk_file)
        if len(gdf) == 0: continue
        
        if gdf.crs != "EPSG:4326": gdf = gdf.to_crs("EPSG:4326")
        
        xmin, ymin, xmax, ymax = gdf.total_bounds
        
        # Update global bounds
        global_xmin = min(global_xmin, xmin)
        global_ymin = min(global_ymin, ymin)
        global_xmax = max(global_xmax, xmax)
        global_ymax = max(global_ymax, ymax)
        
        # Center Calculation
        center_lon = (xmin + xmax) / 2
        center_lat = (ymin + ymax) / 2
        center_ecef = geodetic_to_ecef(center_lon, center_lat, 0)
        
        # Local Projection for Triangulation
        proj_str = f"+proj=ortho +lat_0={center_lat} +lon_0={center_lon}"
        local_proj = pyproj.Transformer.from_crs("EPSG:4326", proj_str, always_xy=True).transform
        
        tile_path = os.path.join(OUTPUT_DIR, tile_name)
        success = create_glb_tile(gdf, tile_path, local_proj, center_ecef)
        
        if success:
             # Transform Matrix = Pure Translation
             transform_matrix = [
                1, 0, 0, 0,
                0, 1, 0, 0,
                0, 0, 1, 0,
                center_ecef[0], center_ecef[1], center_ecef[2], 1
            ]
             
             region = [
                math.radians(max(xmin, -180)),
                math.radians(max(ymin, -90)),
                math.radians(min(xmax, 180)),
                math.radians(min(ymax, 90)),
                0, 400 # Height range
            ]
             
             tiles.append({
                "boundingVolume": {"region": region},
                "geometricError": 0.0,
                "refine": "ADD",
                "content": {"uri": tile_name},
                "transform": transform_matrix
            })

    root_region = [
        math.radians(global_xmin), math.radians(global_ymin),
        math.radians(global_xmax), math.radians(global_ymax),
        0, 500
    ]
    
    tileset = {
        "asset": {"version": "1.1"},
        "geometricError": 500,
        "root": {
            "boundingVolume": {"region": root_region},
            "geometricError": 100,
            "refine": "ADD",
            "children": tiles
        }
    }
    
    tileset_path = os.path.join(OUTPUT_DIR, "tileset.json")
    with open(tileset_path, "w") as f:
        json.dump(tileset, f, indent=2)
    print(f"Tileset saved to {tileset_path} with {len(tiles)} tiles.")

if __name__ == "__main__":
    create_tileset()
