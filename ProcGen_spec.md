# Hierarchical Procedural Generation, Materials & Realism Specification (`ProcGen_spec.md`)

> **Master Inspiration Taxonomy:** [Natural_Objects_Nested_List_Cosmic_to_Ant.md](Natural_Objects_Nested_List_Cosmic_to_Ant.md)
> **Agent Implementation Playbook & Colab Visual Loop:** [PROCGEN_AGENT_GUIDE.md](PROCGEN_AGENT_GUIDE.md)
> **Core Engine Architecture:** [Specification.md](Specification.md)

---

## 1. Creative Vision & Realism Mandate

SPACE aims to render worlds that feel **photographically believable, geologically coherent, and endlessly surprising** across every scale—from distant galaxies and ringed gas giants down to mossy nurse logs, stratified canyon walls, and individual quartz sand grains.

### Realistic Aesthetic Rules (Never Cartoony / Never Plastic)
1. **Physically Grounded Albedos:** Real natural materials are far darker and more desaturated in linear RGB than stylized/cartoony palettes (e.g., pine forest canopy linear albedo `~0.03–0.07`, weathered granite `~0.12–0.22`, dry desert sand `~0.25–0.38`, clean snow `~0.72–0.85`). Avoid neon greens, candy blues, and uniform single-color flat surfaces.
2. **Broken, Asymmetric Organic Silhouettes:** Never represent natural objects with smooth spheres, capsules, or geometric cones. Trees must have leaning or S-curved trunks, flared roots, irregular asymmetric limb forks, and porous carved foliage crowns; rocks must have cleaved planar fracture faces and angular edges; coastlines and canyons must show erosion, ledges, and talus.
3. **Slope, Moisture & Stratification Breakup:** Terrain must never look like flat painted noise. Steep hillsides expose underlying stratified bedrock and talus; valleys collect moisture, dark humus, or river gravel; sunlit crests dry out while shadowed hollows grow moss and lichen.
4. **Atmospheric & Scale Depth:** Real worlds have depth cues at every altitude—swirling planetary weather systems and limb scattering from space, soft drifting cloud shadows and aerial perspective across valleys, dappled foliage shadows in forests, and crisp ambient occlusion and micro-grain at ant scale.

---

## 2. Core Principle: Hierarchical Inheritance with Nested, Grouped Randomness

Every level of procedural generation **depends on higher-order generations** by inheriting physical constraints, environmental parameters, and shifted **probabilities**—while still retaining **strong, nested, grouped randomness** so no two systems, planets, biomes, groves, or trees look repetitive.

### 2.1 The Inheritance Chain (Cosmic → Ant)

```text
Star Sector / Galaxy
 └─► Star (mass, temperature, luminosity, spectral color, granulation & sunspots)
      └─► Planet (orbital insolation → archetype weights, radius, gravity/relief,
          atmosphere, cloud cover, volcanism, ring probability, spectral flora shift)
           ├─► Moons (inherited parent archetype & tidal heating → Io-volcanic /
           │   Europa-glacial around gas giants; cratered lunar around terrestrials)
           └─► Macro Geological Provinces (tectonic continents, ocean basins,
                mountain belts, desert ergs, canyonlands, ice sheets, calderas, maria)
                └─► Nested Biomes & Climate Zones (latitude × elevation × moisture ×
                     regional biome noise → rainforest, boreal taiga, temperate oak,
                     savanna, dune sea, red canyonland, salt playa, tundra, coral reef)
                     └─► Grouped Clusters / Micro-Habitats (old-growth groves, forest
                          clearings, rocky outcrops, dune fields, boulder talus fans,
                          tide-pool coves, crater ejecta blankets)
                          └─► Individual Objects (species-specific trees, cacti, nurse
                               logs, cliff arches, angular boulders, dunes, craters)
                               └─► Child Sub-Structures (buttress roots, crooked limbs,
                                    secondary branches, porous leaf clusters, bark
                                    furrows, mushrooms, ferns, wind ripples, cobbles)
                                    └─► Millimeter Micro-Detail (leaves, twigs, resin/
                                         bark chips, moss shoots, pebbles, sand grains)
```

### 2.2 Probabilistic Inheritance + Grouped Randomness Rules
* **Bias, Don't Dictate:** Higher-order parameters shift probability distributions rather than hard-locking identical outputs. For example:
  * High insolation near a hot star makes `RockyVolcanic` and `AridDesert` worlds *much more likely*, while still allowing rare heat-trapped `GasGiant` or cloud-shielded worlds.
  * A humid temperate forest biome makes broadleaf oak groves and damp mossy nurse logs *likely*, yet grouped randomness still carves open sunny meadows, rocky granite outcrops, or mixed conifer patches inside it.
  * A sand sea (`erg`) makes sweeping knife-edge dunes and wind-blown sand ripples dominant, while localized grouped seeds still create rocky inselbergs, salt playas, or cactus wadis.
* **Nested Grouping (Spatial Clustering):** Randomness is never pure white noise. Each spatial tier owns a cluster field (e.g., `2 km` biome province → `256 m` habitat patch → `48 m` grove/boulder-field cluster → `16 m` object cell → `2 m` / `0.5 m` child cluster) so trees form real groves with clearings, rocks form scree fields and boulder piles, ferns cluster around damp roots, and mushrooms grow near rotting nurse logs.
* **Deterministic Parent Seeds:** Every child object derives its RNG seed directly from its parent cell ID + parent properties so finer clipmap levels always refine the **exact same** parent object in world space with zero drift.

---

## 3. Scale-Gated Progressive LOD Refinement & Thin-Geometry Strategy

Because **bricks are the single source of truth** ([Specification.md §2.3](Specification.md)) and every active brick targets **strictly `0.50 – 1.00` screen pixels per sample** (`step_7(L) ≤ 1.0 px`) via the 2-level sparse frustum-shifted clipmap, procedural generation is explicitly organized into **scale-gated LOD tiers** driven by `s(L)`.

### 3.1 Why Scale-Gated Nesting Makes Each Level Simple & Fast
1. **Eliminates Redundant Bake Work:** Baking a `4 m` brick never evaluates branches, twigs, leaves, pebbles, or sand grains; baking a `2 cm` brick only runs on the visible ray-demanded shell immediately around the camera. Each individual LOD level stays concise and fast.
2. **Prevents Thin-Geometry Brick Aliasing (Explicit Nyquist Gate):** An SDF brick at voxel spacing `s` can only cleanly resolve solid features whose width is at least **`~1.35–2.40 × s`**. Every thin 3D feature (trunks, limbs, secondary forks, porous leaf cutouts, grass blades, twigs) is gated by `nyquist_weight(feature_width, s(L)) = smoothstep(1.35 * s(L), 2.40 * s(L), feature_width)` so it never fragments into floating voxel dust in coarser bricks.
3. **Volume-Preserving Parent → Child Refinement:** Rather than popping trees in/out or swapping unrelated models as the camera approaches, each finer LOD tier **refines and carves** the exact bounding envelope established by the tier above it from the same deterministic parent seed so silhouettes and visual density stay stable without popping:

| LOD Band (`s(L)`) | Typical Viewing Distance (`≤ 1 px`) | Trees & Vegetation | Grass & Ground Cover | Dunes & Deserts | Cliffs, Rocks & Craters |
| --- | --- | --- | --- | --- | --- |
| **Tier 0 — Orbital / Macro**<br>`s ≥ 64 m` (`L16+`) | `> 70 km` | Forest biome tint on terrain (`material_id` only; zero prop SDFs) | Biome color / moisture tint | Erg sand seas, canyon gorges, salt playa basins | Continents, mountain ranges, tectonic ridges, giant impact basins & dark maria |
| **Tier 1 — Landscape / Coarse**<br>`s = 2 m – 32 m` (`L11–L15`) | `2.2 km – 40 km` | **Volume-preserving coarse tree canopy envelopes** (single rough foliage envelope per parent seed; zero thin branches or gyroid carving) | Continuous undulating grassy terrain heightfield | Individual sand dunes, knife-edge crests, stepped canyon mesas & buttes | Cliff bands, glacial U-valleys, medium craters (rims + central peaks), talus fans |
| **Tier 2 — Meso / Structural**<br>`s = 0.25 m – 1.0 m` (`L08–L10`) | `280 m – 2.2 km` | **Parent-derived tree skeleton + crown lobes:** leaning trunk, buttress root flares, primary crooked limbs (Nyquist-gated), multi-lobe canopy volumes; fallen nurse logs; columnar cacti | Undulating mossy/turf terrain + low shrub mounds | Dune slip faces, weathered canyon rock ledges, angular desert boulders | Cleaved angular boulders, vertical cliff fissures, glacial crevasses, pahoehoe lava mounds, small craters |
| **Tier 3 — Fine / Carved**<br>`s = 0.02 m – 0.12 m` (`L04–L07`) | `22 m – 280 m` | **Secondary branches + 3D porous leaf-cluster carving** (`nyquist_weight(0.35, s)` activates gyroid cutouts inside parent lobes so sky peeks through), furrowed bark relief, fern rosettes | Distinct grass tussocks / heather mounds, fallen branches, forest floor rock piles | Crisp wind-blown sand ripples, desert pavement interlocking stones, polygonal mud/salt crust cracks | Rock fracture ledges, cobbles, mossy stones, lava folds, sulfur/silica crusts, regolith clusters |
| **Tier 4 — Ant / Micro**<br>`s = 1 mm – 1.5 cm` (`L00–L03`) | `0.5 m – 22 m` | **Fine twigs, bark ridges/chips, wild mushrooms, fallen leaves/pinecones/acorns** | **Individual 3D grass tufts/blades** (strictly gated via `nyquist_weight` to `s ≤ 2 cm`!), moss shoots, humus litter | **Coarse sand grains**, ventifact pebbles, salt crystal nodules | Pebbles, gravel stones, mineral grit, volcanic lapilli, shell fragments |

### 3.2 Thin-Geometry Rules of Thumb
* **Trees:** At `s ≈ 2–8 m` (Tier 1), a tree bakes as a fast, solid-but-irregular canopy envelope matching the aggregate visual weight of its child lobes. As `s` drops below `~1.2 m` (Tier 2), `nyquist_weight` smoothly reveals the gnarled trunk and primary crooked limbs while splitting the envelope into asymmetric lobes. Below `~0.20 m` (Tier 3), 3D porous carving opens sunlit gaps through the crown and reveals secondary forks and bark furrows.
* **Grass:** Never try to bake `5 mm` grass blades at `0.1 m` or `1 m` voxel spacing. Grass is represented as undulating natural turf (with mottled grass/soil/clover material variation) at all macro/meso distances; genuine 3D grass tufts and blades only activate inside ultra-fine `L00–L03` bricks right around an ant-scale camera.
* **Canopy Opacity:** Baked foliage `material_id`s carry partial shadow `opacity` (`~0.66–0.76`) so clipmap shadow rays cast natural dappled sunlight under trees even before individual leaves resolve.

---

## 4. Material System & Baked PBR Taxonomy

Bricks store a lossless hard `material_id` (`0..127` in `.g`), indexing a per-body **`MaterialPbr`** table (currently 64 slots per body, expandable to 128). Every ray—viewing, shadow, reflection, and GI—uses these exact material definitions.

### 4.1 PBR Material Families (Per-Body Calibrated)
Each planet/moon generates its material palette hierarchically from its parent star color, archetype, climate, and seed:

| Slot Group | Material Family | Key PBR Traits |
| --- | --- | --- |
| `0–4` | **Water, Surf, Snow & Ice** | Deep/shallow ocean (`is_water = 1`, low roughness, Fresnel reflection), alpine snow (high SSS), glacial blue crevasse ice (low roughness, deep cyan SSS), breaking shoreline surf foam, shallow coral reef limestone. |
| `5–11` | **Soils, Sands & Lowland Biomes** | Wind-sculpted dune sand, wet dark tidal beach sand (mirror sheen), temperate meadow turf, dense dark forest floor humus, dry savanna grass, tundra lichen/moss, dry salt playa evaporite crust, riverbeds. |
| `12–16, 30–36` | **Multi-Species Flora & Forest Props** | Broadleaf oak furrowed bark/limbs/porous canopy (with green-gold backlit SSS), boreal conifer russet bark & blue-spruce needle skirts, pale acacia/birch bark & olive umbrella canopy, waxy fluted desert cactus, mossy fallen nurse logs, wild forest mushrooms, understory ferns/shrubs. |
| `17–21, 40–42, 51` | **Geological Rock & Sedimentary Provinces** | Weathered granite cliffs, alpine talus/scree, cleaved angular boulders, stratified red Navajo canyon sandstone, ochre badland shale/clay, sun-varnished desert pavement, damp mossy cliff slate. |
| `22, 45–46` | **Volcanic & Geothermal** | Molten magma fissures (HDR orange-gold `emissive`, active volcanic worlds only), ropy cooled pahoehoe basalt, yellow-ochre sulfur & silica sinter crusts. |
| `23–24, 28–29, 49–50` | **Gas Giant Atmospheres** | Equatorial dark belts, pale ammonia cloud zones, sheared ochre bands, anticyclonic Great Red Spot storm vortices, polar slate-indigo hazes. |
| `25–27, 43–44, 47–48` | **Glacial, Polar & Lunar** | Frosted snow ridges, deep sapphire crevasse walls, sub-arctic permafrost moss, dark lunar mare basalt, bright crater impact ejecta regolith. |

### 4.2 Micro-Surface Shading Detail (Zero Extra SDF Rays)
Because each baked brick sample now matches `≤ 1` screen pixel, baked geometry carries the true 3D silhouette and relief while the fragment shading pass can optionally pair the baked `material_id` with lightweight, world-locked micro-surface modulation (normal perturbation + albedo/roughness variation keyed directly to `material_id`—e.g., animated ocean swells, horizontal sandstone strata bands, vertical bark furrows, leafy cluster dapple, wind sand ripples, quartz micro-sparkle, molten magma crust plates) for sub-pixel optical texture without extra SDF rays.

---

## 5. Cosmic & Orbital Visual Layer (Outside Fine Clipmaps)

When viewing celestial bodies from deep space or high orbit—outside the camera's fine clipmap brick domain—dedicated analytical/volumetric orbital layers provide realistic cosmic scale (with long-term space-scale brick/impostor strategies left open for future design):

1. **Deep Space & Milky Way:** Inclined galactic plane luminous star-cloud band with a dark branching interstellar dust rift, warm galactic core glow, and multi-spectral pinpoint stars (O/B blue-white through K/M amber).
2. **Stars:** Animated 3D convective solar granulation, mid-latitude magnetic sunspot groups (dark umbra + bright faculae), limb darkening, and HDR solar corona.
3. **Planetary Ring Systems:** Multi-band icy/silicate ringlets with Cassini & Encke gaps, forward/back-scatter phase lighting, soft planet eclipse shadows cast onto the rings, depth-correct compositing in front of and behind planets, and crisp ring shadow bands cast onto the parent planet's cloud tops.
4. **Swirling Planetary Cloud Decks:** Domain-warped cyclonic weather fronts on atmospheric worlds—visible as sunlit 3D-shaded clouds from orbit, soft drifting cloud shadows on continents/oceans below, and cumulus/cirrus wisps looking upward from the surface.

---

## 6. Taxonomy Roadmap (Aligned with `Natural_Objects_Nested_List_Cosmic_to_Ant.md`)

1. **Stage 1 — Brick-Only Pipeline & Tiered LOD Foundation:** Enforce brick-only geometry/material access inside the 54 clipmap levels (coarser-brick fallback on `UNINIT`), cleanly separate `bake_brick.wgsl` / `sdf.wgsl` evaluation by `s(L)` LOD tier, and guarantee volume-preserving coarse→fine transitions.
2. **Stage 2 — Realistic Planetary & Biome Provinces:** Multi-scale impact craters (maria, basins, rims, central peaks), stratified sandstone canyons/mesas & badlands, knife-edge sand dunes & salt playas, glacial crevasses & alpine cliffs, coral reefs & wet tidal coasts, active volcanic calderas/lava/sulfur, planetary rings & swirling cloud decks.
3. **Stage 3 — Hierarchical Multi-Species Flora & Ground Structures:** Broadleaf oaks, boreal conifers, savanna acacias, desert cacti, mangrove/tropical emergent stands, fallen nurse logs, cleaved angular boulder fields, and porous 3D-carved canopies with progressive blob → limb → leaf-cluster refinement.
4. **Stage 4 — Ant-Scale Micro Ecosystems:** Millimeter-resolved bark ridges, mushrooms, ferns, leaves/pinecones/acorns, tide-pool shells, sand ripples & quartz grains, moss shoots, and micro-level grass tufts (strictly gated to `L00–L03`).
5. **Stage 5 — Space-Scale & Interstellar Tactics (Future Design):** Dedicated strategy for seamless transitions beyond the 54 camera-centered LODs (nebulae, star clusters, asteroid belts, ring ice boulders, and high-resolution orbital planet representations).
