# Equilibrium Animations: Overview and Features

## What Are Equilibrium Animations?

Equilibrium animations are time-sequenced visualizations that show the evolution of plasma equilibria from TRANSP (Transport Simulation) runs. These animations display how the magnetic field structure, plasma shape, and key parameters change over time or across different simulation runs.

### What the Animations Show

The equilibrium animations visualize several key aspects of tokamak plasma physics:

#### 1. **Poloidal Flux Distribution (Ψ(R,Z))**
- The main visualization shows the **poloidal magnetic flux** as a color-coded 2D map in the R-Z plane (radial vs. vertical coordinates)
- The flux contours represent magnetic field lines projected onto the poloidal plane
- Color intensity indicates flux magnitude, with the colorbar showing flux values in normalized units
- This is the fundamental quantity that determines the plasma equilibrium structure

#### 2. **Plasma Boundary (LCFS - Last Closed Flux Surface)**
- **Cyan line**: The Last Closed Flux Surface (LCFS) - the outermost closed magnetic surface that defines the plasma boundary
- This represents the actual shape and size of the plasma
- The LCFS is computed using a stable contour-finding algorithm that ensures the boundary is physically meaningful

#### 3. **Separatrix and X-points**
- **Red line**: The separatrix - the boundary between closed and open field lines
- **Magenta X markers**: X-points - magnetic null points where the separatrix intersects itself
- These features indicate whether the plasma is **diverted** (has X-points) or **limited** (no X-points)
- Diverted configurations are important for controlling plasma-wall interactions

#### 4. **Magnetic Axis**
- **Black dot**: The magnetic axis - the center of the magnetic field structure
- This is typically the location of minimum (or maximum) flux, depending on the field direction
- The axis position (R_mag, Z_mag) is a key parameter for equilibrium characterization

#### 5. **Wall and Strike Points**
- **Gray line**: The tokamak wall structure (if available)
- **Black dots**: Strike points - locations where the separatrix intersects the wall
- These are critical for understanding heat and particle loads on plasma-facing components

#### 6. **Geometric Parameters**
The animation title displays key Miller parameters that characterize the plasma shape:
- **R₀**: Major radius (center of the plasma)
- **a**: Minor radius (half-width of the plasma)
- **κ (kappa)**: Elongation (ratio of vertical to horizontal extent)
- **δ (delta)**: Triangularity (how "pointed" the plasma is)
- **dR_sep**: Distance between LCFS and separatrix at the outboard midplane
- **q₀**: Safety factor on axis
- **q₉₅**: Safety factor at 95% flux surface

#### 7. **Profile Panels**
The full panel animations include additional subplots showing:
- **Flux profiles** (top-right): Safety factor (q), pressure (p), current density (j), and their derivatives (ff', p')
- **Plasma profiles** (bottom-right): Electron density (n_e) and temperature (T_e) as functions of normalized flux

### Animation Types

The repository supports several types of equilibrium animations:

1. **Simple Flux Animations**: Show only the poloidal flux map evolving over time/runs
2. **Panel Animations**: Full 2×2 layout with flux map, profiles, and parameter annotations
3. **Profile-Only Animations**: Focus on the flux and plasma profiles without the flux map

## Repository Features for Equilibrium Animations

### 1. **Equilibrium Extraction from TRANSP CDF Files**

The `extract_equilibrium_from_cdf()` function reads equilibrium data from TRANSP NetCDF files:

- Extracts poloidal flux (PSIRZ) on R-Z grids
- Retrieves geometric parameters (R0, Z0, magnetic axis positions)
- Extracts plasma profiles (q, p, j, ne, Te) as functions of normalized flux
- Handles different TRANSP data formats and variable naming conventions
- Supports time-indexed extraction for time-dependent analysis

### 2. **Advanced Postprocessing**

The `postprocess_equilibrium()` function performs sophisticated analysis:

#### **LCFS Detection**
- Uses stable contour-finding algorithm to identify the Last Closed Flux Surface
- Ensures the boundary is closed and contains the magnetic axis
- Handles edge cases and noisy data

#### **X-point Detection**
- Automatically detects magnetic null points (X-points) using gradient analysis
- Identifies saddle points in the flux distribution
- Classifies equilibria as diverted (has X-points) or limited (no X-points)

#### **Separatrix Extraction**
- Finds the separatrix contour that passes through X-points
- Handles multiple X-points and complex separatrix structures
- Falls back to boundary data if available

#### **Miller Parameter Calculation**
- Computes geometric parameters: R₀, a, κ, δ
- Calculates upper and lower triangularity separately
- Determines gaps between plasma and wall/grid boundaries

#### **dR_sep Calculation**
- Computes the distance between LCFS and separatrix at the outboard midplane
- Critical parameter for understanding divertor configuration
- Handles both diverted and limited cases

#### **Strike Point Detection**
- Finds intersection points between separatrix and wall
- Important for heat load analysis

### 3. **Visualization Functions**

#### **`plot_equilibrium_matplotlib()`**
Creates comprehensive equilibrium plots with:
- 2×2 grid layout for multi-panel visualization
- Customizable display options (wall, grid, time annotations, X-point zoom)
- Automatic color scaling for flux visualization
- Profile plotting with dual y-axes where needed
- Parameter summary in plot title

#### **`plot_profiles_only_matplotlib()`**
Focused visualization of plasma profiles without the flux map:
- Useful for profile evolution studies
- Cleaner layout for presentations

### 4. **Animation Creation**

#### **`create_equilibrium_animation()`**
- Creates Matplotlib FuncAnimation objects from lists of equilibrium data
- Maintains consistent color scaling across frames
- Supports custom frame labels
- Configurable frame rate (fps) and bitrate

#### **`save_equilibrium_animation()`**
- Saves animations as MP4 files using ffmpeg
- Automatically resolves ffmpeg path from environment or system
- Supports custom codec settings and pixel formats

#### **`save_equilibrium_gif()`**
- Saves animations as GIF files using Pillow
- Useful for web sharing and presentations
- Supports looping and frame duration control

### 5. **Panel Animation Generation**

#### **`save_equilibrium_panel_animation()`**
- Renders full-panel plots for each frame
- Creates high-quality MP4 videos with all visualization elements
- Supports frame holding (repeating frames for emphasis)
- Optional GIF output
- Uses ffmpeg for efficient encoding

#### **`save_profiles_panel_animation()`**
- Creates profile-only animations
- Focuses on flux and plasma profile evolution
- Useful for studying profile dynamics

### 6. **Batch Processing**

The `TranspInterpreter` class provides batch processing capabilities:

#### **`run_batch()`**
- Processes multiple TRANSP runs simultaneously
- Extracts equilibrium data for lists of (shot, run_id) pairs
- Filters runs based on GS error thresholds
- Handles errors gracefully with detailed reporting

#### **`save_batch_artifacts()`**
- Creates animations from batch-processed equilibria
- Generates multiple output formats (MP4, GIF)
- Saves run metadata (CSV, JSON)
- Creates comprehensive reports with Miller parameters

### 7. **Data Export and Reporting**

#### **Batch Reports**
- CSV and JSON formats for parameter summaries
- Includes all Miller parameters, safety factors, and diverted classification
- Easy import into analysis tools and spreadsheets

#### **Zarr Storage**
- Optional Zarr format output for efficient array storage
- Supports large-scale equilibrium databases
- Enables fast random access to equilibrium data

### 8. **CLI Integration**

The command-line interface provides easy access to animation features:

```bash
# Create panel animation from first 10 runs
transpai --config config.yaml --batch-first10 --save-artifacts --save-panel-animation

# Include GIF output
transpai --config config.yaml --batch-first10 --save-artifacts --save-gif

# Custom frame rate and bitrate
transpai --config config.yaml --batch-first10 --save-artifacts --fps 10 --bitrate 8000
```

### 9. **Flexible Configuration**

- YAML-based configuration for easy customization
- Supports time-index selection for time-dependent analysis
- Configurable output directories and file naming
- Verbosity control for debugging

### 10. **Error Handling and Quality Control**

- GS error filtering to exclude low-quality equilibria
- Graceful handling of missing data
- Detailed error reporting in batch processing
- Validation of equilibrium data before visualization

## Use Cases

Equilibrium animations are useful for:

1. **Parametric Space Exploration**: Visualizing how equilibria vary across different TRANSP runs
2. **Time Evolution Studies**: Understanding how plasma equilibrium changes during a discharge
3. **Quality Assessment**: Quickly identifying problematic equilibria or data issues
4. **Presentation and Communication**: Creating visual materials for papers and talks
5. **Validation**: Comparing generated equilibria with TRANSP reference data
6. **Training**: Teaching plasma physics concepts through visualization

## Technical Details

### File Formats
- **Input**: TRANSP NetCDF (.cdf) files
- **Output**: MP4 (H.264), GIF, PNG frames
- **Data**: JSON, CSV, Zarr for metadata and parameters

### Dependencies
- **Visualization**: matplotlib, numpy
- **Video Encoding**: ffmpeg (for MP4)
- **GIF Creation**: Pillow (for GIF)
- **Data Handling**: netCDF4, pandas

### Performance
- Frame-by-frame rendering for high-quality output
- Efficient encoding with configurable compression
- Batch processing with error recovery
- Optional parallel processing for large datasets

## Example Workflow

```python
from transpai import TranspInterpreter, Config

# Load configuration
config = Config.from_yaml("config/example_config.yaml")

# Create interpreter
interpreter = TranspInterpreter(config)

# Process batch and create animations
results = interpreter.save_batch_artifacts(
    artifacts_dir="artifacts/",
    base_name="sample50_random_gscurated",
    save_panel_animation=True,
    save_gif=True,
    fps=10
)

# Access generated files
print(f"Panel animation: {results['panel_animation']}")
print(f"GIF: {results['panel_animation'].with_suffix('.gif')}")
```

This workflow creates comprehensive equilibrium animations that visualize the complex magnetic field structures and plasma parameters from TRANSP simulations, making it easier to understand and analyze tokamak plasma equilibria.
