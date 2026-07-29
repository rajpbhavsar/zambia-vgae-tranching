import geopandas as gpd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_FILE = PROJECT_ROOT / "data" / "external" / "natural_earth" / "ne_10m_admin_0_countries.shp"

def load_zambia_boundary():
    gdf = gpd.read_file(BOUNDARY_FILE)
    zambia = gdf[gdf["ADMIN"] == "Zambia"].copy()
    if zambia.empty:
        raise ValueError("Zambia boundary not found in shapefile. Check the file path and ADMIN column.")
    return zambia.to_crs(epsg=4326)

def dataframe_to_geodf(df, lon_col="lon", lat_col="lat"):
    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs="EPSG:4326",
    )
    return gdf