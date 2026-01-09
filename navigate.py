# nav_pipeline.py
import json, os, re, math, requests
from openai import OpenAI

# -----------------------
# I/O
# -----------------------
def load_json(filepath):
    with open(filepath, encoding='utf-8') as f:
        return json.load(f)

def save_json(obj, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

# -----------------------
# Geo helpers
# -----------------------
def _centroid(coords):
    # coords: list[[lon,lat], ...]
    if not coords:
        return None
    sx = sy = 0.0
    for lon, lat in coords:
        sx += lon; sy += lat
    n = len(coords)
    return [sx / n, sy / n]

def _flatten_rings(poly_coords):
    # Polygon: [outer_ring, hole1, ...]; MultiPolygon: [[poly1], [poly2], ...]
    flat = []
    for ring in poly_coords:
        # ring is list[[lon,lat], ...]
        if ring and isinstance(ring[0], list):
            flat.extend(ring)
    return flat

def normalize_name(s):
    s = s or ""
    s = s.strip().lower()
    # unify whitespace & hyphens (e.g., hall-14 vs hall 14)
    s = re.sub(r"[\s\-]+", " ", s)
    return s

def extract_locations(geojson):
    """Collect named features with a representative lon,lat coordinate."""
    locations = []
    for feat in geojson.get("features", []):
        props = feat.get("properties", {}) or {}
        geom = feat.get("geometry", {}) or {}
        if not geom:
            continue

        # Prefer a set of possible name keys
        name_candidates = [props.get(k) for k in ["name", "name:en", "short_name", "alt_name", "official_name"]]
        name = next((n for n in name_candidates if n), None)
        if not name:
            continue

        gtype = geom.get("type")
        coord = None

        try:
            if gtype == "Point":
                coord = geom["coordinates"]  # [lon, lat]
            elif gtype == "LineString":
                coords = geom.get("coordinates", [])
                if coords:
                    coord = coords[len(coords)//2]  # mid point
            elif gtype == "MultiLineString":
                lines = geom.get("coordinates", [])
                longest = max(lines, key=lambda ls: len(ls)) if lines else []
                if longest:
                    coord = longest[len(longest)//2]
            elif gtype == "Polygon":
                poly = geom.get("coordinates", [])
                flat = _flatten_rings(poly)
                coord = _centroid(flat) if flat else None
            elif gtype == "MultiPolygon":
                mpoly = geom.get("coordinates", [])
                # Pick polygon with most vertices
                best = max(mpoly, key=lambda p: sum(len(r) for r in p)) if mpoly else []
                flat = _flatten_rings(best)
                coord = _centroid(flat) if flat else None
            else:
                continue
        except Exception:
            continue

        if not coord or not (isinstance(coord, list) and len(coord) >= 2):
            continue

        # Feature type hint
        ftype = props.get("amenity") or props.get("building") or props.get("highway") or props.get("shop") or "location"

        # Index with multiple keys to make matching easier later
        key_names = set()
        for k in ["name", "name:en", "short_name", "alt_name", "official_name"]:
            if props.get(k):
                key_names.add(props[k])

        locations.append({
            "primary_name": name,
            "all_names": sorted(list(key_names)),
            "type": ftype,
            "coordinates": coord
        })
    return locations

# -----------------------
# Matching helpers
# -----------------------
def score_match(query_name_norm, loc_names_norm):
    """
    Return a (score, matched_string) where higher is better.
    Avoids Hall 1 matching Hall 14 by using token boundaries.
    """
    # exact
    for n in loc_names_norm:
        if query_name_norm == n:
            return (100, n)
    # startswith at token boundary
    for n in loc_names_norm:
        if query_name_norm.startswith(n + " ") or n.startswith(query_name_norm + " "):
            return (90, n)
    # whole-word containment (token boundary on both sides)
    for n in loc_names_norm:
        if re.search(rf"\b{re.escape(query_name_norm)}\b", n):
            return (80, n)
        if re.search(rf"\b{re.escape(n)}\b", query_name_norm):
            return (75, n)
    # loose contains (lowest)
    for n in loc_names_norm:
        if query_name_norm in n or n in query_name_norm:
            return (60, n)
    return (0, None)

def build_index(locations):
    index = []
    for loc in locations:
        norm_names = [normalize_name(n) for n in loc["all_names"]]
        index.append((norm_names, loc))
    return index

def best_lookup(name, index):
    qn = normalize_name(name)
    best = (0, None)
    for norm_names, loc in index:
        s, _ = score_match(qn, norm_names)
        if s > best[0]:
            best = (s, loc)
    return best[1]

# -----------------------
# Qwen parsing
# -----------------------
def parse_navigation_query(query, locations):
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise ValueError("DASHSCOPE_API_KEY environment variable not set")

    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    )

    # Keep list short to avoid prompt bloat if huge:
    # include only names, not coordinates
    flat_names = []
    for loc in locations:
        flat_names.extend(loc["all_names"])
    flat_names = sorted(set(flat_names))

    system_prompt = (
        "You extract start and end points from navigation queries.\n\n"
        "Return ONLY valid JSON (no markdown):\n"
        "{\n"
        '  "starting_point": "exact location name",\n'
        '  "ending_point": "exact location name",\n'
        '  "confidence": "high|medium|low",\n'
        '  "notes": "clarifications if needed"\n'
        "}\n\n"
        "Rules:\n"
        "- Match names exactly from the provided list where possible\n"
        '- If query is like "from X to Y": X is start, Y is end\n'
        "- If ambiguous or missing, set confidence lower and explain in notes"
    )

    # Keep the list compact
    user_prompt = (
        "Available NTU locations (names only):\n"
        + "\n".join(flat_names[:1500])  # safety cap
        + f"\n\nQuery: \"{query}\"\n\nReturn JSON."
    )

    resp = client.chat.completions.create(
        model="qwen-max",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0
    )

    content = resp.choices[0].message.content.strip()

    # Strip accidental code fencing
    if content.startswith("```"):
        lines = content.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            content = "\n".join(lines[1:-1]).strip()
            if content.lower().startswith("json"):
                content = content[4:].strip()

    # Robust JSON load
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        # minimal fallback to avoid crashing
        result = {"starting_point": "", "ending_point": "", "confidence": "low", "notes": f"Bad JSON: {content[:200]}"}

    # Attach coordinates/types by best match (not naive substring)
    idx = build_index(locations)
    for key in ["starting_point", "ending_point"]:
        name = result.get(key, "") or ""
        loc = best_lookup(name, idx) if name else None
        if loc:
            result[f"{key}_coordinates"] = loc["coordinates"]
            result[f"{key}_type"] = loc["type"]
            # also snap to a canonical name (primary_name)
            result[key] = loc["primary_name"]

    return result

# -----------------------
# OSRM
# -----------------------
def route_osrm(start_lonlat, end_lonlat, base_url="http://localhost:5000", profile="foot"):
    """
    start_lonlat/end_lonlat: [lon, lat]
    Returns GeoJSON LineString and distance/duration from OSRM.
    """
    slon, slat = start_lonlat
    elon, elat = end_lonlat
    url = f"{base_url}/route/v1/{profile}/{slon},{slat};{elon},{elat}"
    params = {
        "overview": "full",
        "geometries": "geojson",
        "annotations": "false",
        "alternatives": "false",
        "steps": "false",
    }
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    data = r.json()
    if not data.get("routes"):
        raise RuntimeError(f"OSRM returned no routes: {data}")
    route = data["routes"][0]
    return {
        "geometry": route["geometry"],  # GeoJSON LineString
        "distance_m": route["distance"],
        "duration_s": route["duration"]
    }

# -----------------------
# Visualization
# -----------------------
def save_folium(route_geojson, start, end, out_html="route.html"):
    try:
        import folium
    except ImportError:
        print("Folium not installed; skipping map. pip install folium")
        return

    # center map roughly between start and end
    center = [(start[1] + end[1]) / 2.0, (start[0] + end[0]) / 2.0]
    m = folium.Map(location=center, zoom_start=16, control_scale=True)

    folium.Marker(location=[start[1], start[0]], popup="Start", tooltip="Start").add_to(m)
    folium.Marker(location=[end[1], end[0]], popup="End", tooltip="End").add_to(m)

    folium.GeoJson(route_geojson, name="route").add_to(m)
    folium.LayerControl().add_to(m)
    m.save(out_html)
    print(f"✓ Saved map to {out_html}")

# -----------------------
# Main
# -----------------------
def main():
    print("=== NTU Navigation Query Parser & Router ===\n")

    # 1) Load campus GeoJSON and extract locations
    print("Loading GeoJSON...")
    geojson = load_json("/home/ziyuf/fyp/overpass_ntu_3414.geojson")

    print("Extracting locations...")
    locations = extract_locations(geojson)
    print(f"✓ Found {len(locations)} named locations")
    save_json(locations, "ntu_locations.json")
    print("✓ Saved ntu_locations.json\n")

    print("="*60)
    print("Enter navigation queries (e.g., 'Go from Hall 14 to NS')")
    print("Type 'q' to quit.")
    print("="*60)

    while True:
        query = input("\n> ").strip()
        if query.lower() in {"q", "quit", "exit"}:
            break
        if not query:
            continue

        try:
            print("\nParsing with Qwen...")
            result = parse_navigation_query(query, locations)
            print(json.dumps(result, indent=2, ensure_ascii=False))

            sp = result.get("starting_point_coordinates")
            ep = result.get("ending_point_coordinates")

            if not sp or not ep:
                print("! Missing start or end coordinates; cannot route.")
                continue

            print("\nQuerying OSRM...")
            route = route_osrm(sp, ep, base_url=os.getenv("OSRM_URL", "http://localhost:5000"), profile="foot")
            print(f"✓ Distance: {route['distance_m']:.1f} m | Duration: {route['duration_s']/60:.1f} min")

            # Save route GeoJSON for downstream use
            save_json(route, "route_result.json")
            print("✓ Saved route_result.json")

            # Optional: visualize if folium available
            save_folium(route["geometry"], sp, ep, out_html="route.html")

        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
