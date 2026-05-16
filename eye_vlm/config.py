"""Load and expose configuration from configs/default.yaml + environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

_CONFIG_PATH = Path(__file__).parent.parent / "configs" / "default.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def _apply_env_overrides(cfg: dict[str, Any]) -> None:
    if root := os.getenv("EYE_DATA_ROOT"):
        cfg["data"]["root"] = root
    if root := os.getenv("EYE_OUTPUT_ROOT"):
        cfg["models"]["output_root"] = root


_raw = _load_yaml(_CONFIG_PATH)
_apply_env_overrides(_raw)

# ── top-level namespaces ──────────────────────────────────────────────────────
data: dict[str, Any]       = _raw["data"]
models: dict[str, Any]     = _raw["models"]
vit_training: dict[str, Any] = _raw["vit_training"]
vlm_training: dict[str, Any] = _raw["vlm_training"]
gradcam_cfg: dict[str, Any]  = _raw["gradcam"]
inference: dict[str, Any]  = _raw["inference"]
api: dict[str, Any]        = _raw["api"]
logging_cfg: dict[str, Any] = _raw["logging"]

# ── frequently-used flat values ───────────────────────────────────────────────
CLASSES: list[str] = _raw["classes"]
NUM_CLASSES: int   = len(CLASSES)
CLASS_TO_ID: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
ID_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(CLASSES)}
SEED: int = vit_training["seed"]

# ── per-class clinical captions used as VLM ground-truth targets ──────────────
CAPTIONS: dict[str, dict[str, str]] = {
    "Central Serous Chorioretinopathy": {
        "findings": (
            "Serous fluid accumulation beneath the neurosensory retina creating a dome-shaped "
            "detachment in the macular region. Subretinal fluid appears as a hyporeflective space "
            "between the retinal pigment epithelium and the overlying neurosensory retina."
        ),
        "affected_regions": "Macula, subfoveal and perifoveal area",
        "disease_features": (
            "RPE detachment, subretinal fluid, focal RPE leak point, choroidal thickening "
            "(pachychoroid), absence of hard exudates"
        ),
        "key_observations": (
            "Typically unilateral. Associated with stress, corticosteroid use, or type-A personality. "
            "May show gravitational shifting of subretinal fluid."
        ),
    },
    "Diabetic Retinopathy": {
        "findings": (
            "Multiple microaneurysms appearing as small red dots, flame-shaped and dot-blot "
            "hemorrhages distributed across the retina. Hard exudates forming lipid deposits "
            "visible as bright yellow-white lesions with distinct margins."
        ),
        "affected_regions": "Posterior pole, mid-periphery, perifoveal capillary network",
        "disease_features": (
            "Microaneurysms, dot-blot hemorrhages, hard exudates, cotton-wool spots, "
            "venous beading, intraretinal microvascular abnormalities (IRMA), neovascularization"
        ),
        "key_observations": (
            "Stage correlates with lesion count and presence of neovascularization. "
            "Macular edema may be present with central retinal thickening."
        ),
    },
    "Disc Edema": {
        "findings": (
            "Swollen and hyperemic optic disc with blurred disc margins. Peripapillary "
            "flame-shaped hemorrhages visible at the disc border. Elevated disc surface "
            "with obscuration of vessels at the disc margin."
        ),
        "affected_regions": "Optic nerve head, peripapillary retina",
        "disease_features": (
            "Disc hyperemia, blurred disc margins, peripapillary hemorrhages, "
            "loss of physiological cup, splinter hemorrhages, nerve fiber layer swelling"
        ),
        "key_observations": (
            "May be unilateral (suggestive of local cause) or bilateral (suggests raised ICP). "
            "Requires urgent evaluation for systemic or neurological cause."
        ),
    },
    "Glaucoma": {
        "findings": (
            "Enlarged optic cup with increased cup-to-disc ratio greater than 0.6. "
            "Thinning of the neuroretinal rim particularly in the inferotemporal and "
            "superotemporal sectors. Peripapillary atrophy visible as crescent-shaped "
            "pale zone adjacent to the disc."
        ),
        "affected_regions": "Optic nerve head, neuroretinal rim, peripapillary zone",
        "disease_features": (
            "Increased CDR (>0.6), rim thinning (ISNT rule violation), peripapillary atrophy, "
            "disc hemorrhages, retinal nerve fiber layer defects, bayoneting of vessels"
        ),
        "key_observations": (
            "Progressive optic neuropathy. CDR asymmetry >0.2 between eyes is clinically significant. "
            "Correlate with visual field loss pattern (arcuate scotoma, nasal step)."
        ),
    },
    "Healthy": {
        "findings": "No abnormalities detected. Normal fundus appearance.",
        "affected_regions": "No affected regions identified",
        "disease_features": (
            "Normal optic disc with distinct margins, cup-to-disc ratio <0.5, "
            "intact neuroretinal rim following ISNT rule, healthy foveal reflex, "
            "uniform retinal pigmentation, no hemorrhages or exudates"
        ),
        "key_observations": (
            "Macula flat with normal foveal depression. "
            "Vessels with normal caliber and AV ratio. No signs of pathology."
        ),
    },
    "Macular Scar": {
        "findings": (
            "Dense fibrotic tissue replacing the normal macular architecture. "
            "Well-defined hyperpigmented or whitish-grey lesion at the fovea with "
            "surrounding retinal pigment epithelium disruption and geographic atrophy."
        ),
        "affected_regions": "Fovea, central macula",
        "disease_features": (
            "Fibrotic subretinal membrane, RPE hypertrophy and atrophy, "
            "loss of foveal reflex, surrounding retinal thinning, possible choroidal neovascularization"
        ),
        "key_observations": (
            "Associated with resolved choroidal neovascularization, trauma, or infection. "
            "Represents permanent loss of central photoreceptors; prognosis for central vision is poor."
        ),
    },
    "Myopia": {
        "findings": (
            "Temporal crescent or conus adjacent to the optic disc. Chorioretinal atrophy "
            "visible as pale, well-delineated areas with underlying choroidal vessel visibility. "
            "Posterior staphyloma in high myopia with outward bulging of the posterior pole."
        ),
        "affected_regions": "Peripapillary region, posterior pole, macula (in pathologic myopia)",
        "disease_features": (
            "Myopic conus, peripapillary atrophy, lacquer cracks, Fuchs' spot, "
            "chorioretinal atrophy, posterior staphyloma, tigroid fundus appearance"
        ),
        "key_observations": (
            "Structural changes correlate with axial length. High myopia (>-6D) carries risk of "
            "myopic macular degeneration, CNV, and retinal detachment."
        ),
    },
    "Retinal Detachment": {
        "findings": (
            "Dome-shaped or corrugated elevation of the neurosensory retina separated "
            "from the underlying retinal pigment epithelium. Detached retina appears "
            "grey and opaque with loss of choroidal detail and visible retinal folds."
        ),
        "affected_regions": "Variable — superior quadrant most common, may extend to macula",
        "disease_features": (
            "Retinal elevation, retinal folds (subretinal fluid), bullous detachment, "
            "retinal break or tear at the detachment edge, shifting fluid phenomenon"
        ),
        "key_observations": (
            "Rhegmatogenous RD is most common — caused by retinal break. "
            "Macula-off detachment indicates urgent surgical intervention. "
            "Tobacco dust in vitreous (Shafer's sign) is pathognomonic."
        ),
    },
    "Retinitis Pigmentosa": {
        "findings": (
            "Bone-spicule pigment deposits in the mid-peripheral retina forming classic "
            "perivascular pigment migration pattern. Diffuse retinal atrophy with waxy "
            "pale optic disc and attenuated retinal arterioles."
        ),
        "affected_regions": "Mid-peripheral retina, extending centripetally; optic disc",
        "disease_features": (
            "Bone-spicule pigmentation, arteriolar attenuation, waxy disc pallor, "
            "cystoid macular edema, posterior subcapsular cataract, RPE atrophy"
        ),
        "key_observations": (
            "Progressive rod-cone dystrophy causing peripheral vision loss (tunnel vision) "
            "before central. Electroretinogram (ERG) shows markedly reduced or absent responses. "
            "Genetic inheritance: autosomal dominant, recessive, or X-linked."
        ),
    },
}
