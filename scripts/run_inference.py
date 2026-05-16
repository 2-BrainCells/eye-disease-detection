"""CLI: run full inference on a single fundus image and print the report."""

from __future__ import annotations

import argparse
import json
import sys

from eye_vlm.utils import setup_logging


def main() -> None:
    setup_logging(level="WARNING")  # quiet for CLI use

    parser = argparse.ArgumentParser(description="Eye VLM — fundus image analysis")
    parser.add_argument("--image", required=True, help="Path to fundus image")
    parser.add_argument("--device", default=None, help="'cuda' or 'cpu' (auto if omitted)")
    parser.add_argument("--roi-dir", default=None, help="Directory to save GradCAM ROI crops")
    parser.add_argument("--json", action="store_true", help="Output raw JSON only")
    args = parser.parse_args()

    from eye_vlm.pipeline import predict

    try:
        result = predict(args.image, device=args.device, roi_dir=args.roi_dir)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)

    if args.json:
        out = {
            "report": result.report.model_dump(),
            "priors": [p.model_dump() for p in result.priors],
            "model_version": result.model_version,
            "latency_ms": round(result.latency_ms, 1),
            "image_id": result.image_id,
        }
        print(json.dumps(out, indent=2))
    else:
        r = result.report
        print(f"\n{'='*60}")
        print(f"  Eye VLM Report — model {result.model_version}")
        print(f"{'='*60}")
        print(f"  Diagnosis        : {r.diagnosis}")
        print(f"  Confidence       : {result.priors[0].probability:.1%}")
        print(f"  Findings         : {r.findings}")
        print(f"  Affected regions : {r.affected_regions}")
        print(f"  Disease features : {r.disease_features}")
        print(f"  Key observations : {r.key_observations}")
        print(f"{'='*60}")
        print(f"  Latency: {result.latency_ms:.0f} ms  |  Image ID: {result.image_id}")
        print(f"{'='*60}\n")
        print("DISCLAIMER: This output is a clinical decision-support tool only.")
        print("Final diagnosis must be made by a qualified ophthalmologist.\n")


if __name__ == "__main__":
    main()
