# ruff: noqa: B023, E702
"""Print exact honest Round 10/11 + Full 52.43M comparison tables straight from saved JSONs."""
from __future__ import annotations

import json
import math
from pathlib import Path

D = Path(__file__).resolve().parent


def interp_bpb_at_x(curve: list[dict], x_key: str, target_x: float) -> float | None:
    pts = sorted([(float(r[x_key]), float(r["val_bpb"])) for r in curve], key=lambda t: t[0])
    if not pts or target_x < pts[0][0] or target_x > pts[-1][0] * 1.005:
        return None
    if target_x >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= target_x <= x1:
            if abs(x1 - x0) < 1e-12:
                return y1
            f = (math.log(target_x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return y0 + f * (y1 - y0)
    return pts[-1][1]


def main():
    r5 = json.loads((D / "results_round5.json").read_text())
    b5, m5 = r5[0], r5[1]
    print("=== 26.21M-Token Screen (4.02P, B_eff=32, 0 repeats) ===")
    print(f"  Ref BF16 : bpb={b5['final_val_bpb']:.4f} | 80%={b5['curve'][3]['val_bpb']:.4f} | b/f_F={b5['bwd_flops_over_fwd_flops_avg']:.3f}x | b/f_ms={b5['bwd_ms_over_fwd_ms_avg']:.3f}x | tot={b5['total_ms']:.2f}ms | wc={b5['cum_wallclock_sec']:.1f}s")
    print(f"  Ref MXFP8: bpb={m5['final_val_bpb']:.4f} | 80%={m5['curve'][3]['val_bpb']:.4f} | b/f_F={m5['bwd_flops_over_fwd_flops_avg']:.3f}x | b/f_ms={m5['bwd_ms_over_fwd_ms_avg']:.3f}x | tot={m5['total_ms']:.2f}ms | wc={m5['cum_wallclock_sec']:.1f}s")

    for fn in ("results_round10.json", "results_round11.json", "results_round12.json", "results_round12b.json", "results_round12c.json"):
        p = D / fn
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        print(f"\n  -- {fn} --")
        print(f"  {'Name':28s} {'BPB':>7s} {'dBF16':>7s} {'80%BPB':>7s} {'b/f_F':>6s} {'b/f_ms':>6s} {'fwd':>5s} {'bwd':>5s} {'tot':>5s} {'VRAM':>5s} {'TokM':>5s} {'nnz%':>5s} {'hit%':>5s}")
        for r in rows:
            bpb = r.get("final_val_bpb")
            if bpb is None:
                continue
            p80 = r["curve"][3]["val_bpb"] if len(r["curve"]) >= 4 else float("nan")
            print(
                f"  {r['name']:28s} {bpb:7.4f} {(bpb - b5['final_val_bpb'])*1000:+6.1f}m {p80:7.4f} "
                f"{r['bwd_flops_over_fwd_flops_avg']:5.3f}x {r['bwd_ms_over_fwd_ms_avg']:5.3f}x "
                f"{r['fwd_ms']:5.2f} {r['bwd_ms']:5.2f} {r['total_ms']:5.2f} {r['peak_vram_mb']:5.0f} "
                f"{r['tokens_seen']/1e6:5.2f} {r.get('mlp_avg_nnz_pct', 0):5.2f} {r.get('mlp_sparse_hit_rate', 0)*100:5.1f}"
            )

    r4 = json.loads((D / "results_round4_full50m.json").read_text())
    b4, m4 = r4[0], r4[1]
    for fn_f in ("results_round11_full50m.json", "results_round12_full50m.json"):
      p11 = D / fn_f
      if p11.exists():
        print(f"\n=== Full 52.43M-Token Confirmation: {fn_f} (8.04P, FULL 1.05M-token BF16 val) ===")
        print(f"  Ref BF16 : bpb={b4['final_val_bpb']:.4f} | b/f_F={b4['bwd_flops_over_fwd_flops_avg']:.3f}x | b/f_ms={b4['bwd_ms_over_fwd_ms_avg']:.3f}x | tot={b4['total_ms']:.2f}ms | wc={b4['cum_wallclock_sec']:.1f}s | VRAM={b4['peak_vram_mb']:.0f}MB")
        print(f"  Ref MXFP8: bpb={m4['final_val_bpb']:.4f} | b/f_F={m4['bwd_flops_over_fwd_flops_avg']:.3f}x | b/f_ms={m4['bwd_ms_over_fwd_ms_avg']:.3f}x | tot={m4['total_ms']:.2f}ms | wc={m4['cum_wallclock_sec']:.1f}s | VRAM={m4['peak_vram_mb']:.0f}MB")
        b4_drop = (b4["curve"][-1]["val_bpb"] - b4["curve"][7]["val_bpb"]) * 1000.0
        m4_drop = (m4["curve"][-1]["val_bpb"] - m4["curve"][7]["val_bpb"]) * 1000.0
        print(f"  Cooldown 80%->100%: BF16={b4_drop:+.1f}m | MXFP8={m4_drop:+.1f}m")
        all_rows = json.loads(p11.read_text())
        if fn_f == "results_round12_full50m.json":
            r4_extra = [x for x in r4 if x["name"] in ("F50_T3_ew10_smart_1.00F", "F50_T3_ew10_smart_0.80F", "F50_T3_ew10_smart_isoWC_mx", "F50_T5_ew10_smart_1.00F")]
            all_rows = r4_extra + all_rows
        for r in all_rows:
            vb, vm = r.get("vs_bf16", {}), r.get("vs_mxfp8", {})
            c = r.get("curve", [])
            drop_s = f"{(c[-1]['val_bpb']-c[7]['val_bpb'])*1000:+.1f}m" if len(c) >= 8 else "n/a"
            ep = r["tokens_seen"] / 52_428_800.0
            print(
                f"  {r['name']:40s} bpb={r['final_val_bpb']:.4f} (dB={(r['final_val_bpb']-b4['final_val_bpb'])*1000:+.1f}m dM={(r['final_val_bpb']-m4['final_val_bpb'])*1000:+.1f}m drop={drop_s}) "
                f"| b/f_F={r['bwd_flops_over_fwd_flops_avg']:.3f}x b/f_ms={r['bwd_ms_over_fwd_ms_avg']:.3f}x (vsBf={r['bwd_ms']/b4['fwd_ms']:.3f}x) "
                f"fwd={r['fwd_ms']:.2f} bwd={r['bwd_ms']:.2f} opt={r['opt_ms']:.2f} tot={r['total_ms']:.2f}ms wc={r['cum_wallclock_sec']:.1f}s "
                f"VRAM={r['peak_vram_mb']:.0f}MB tok={r['tokens_seen']/1e6:.2f}M ({ep:.2f}ep) F={r['cum_flops']/1e15:.2f}P nnz={r.get('mlp_avg_nnz_pct',0):.2f}% hit={r.get('mlp_sparse_hit_rate',0)*100:.1f}% "
                f"| vsB(MF={vb.get('m_flop') or 0:.3f}x MWC={vb.get('m_wallclock') or 0:.3f}x) "
                f"| vsM(MF={vm.get('m_flop') or 0:.3f}x MWC={vm.get('m_wallclock') or 0:.3f}x)"
            )
            # Also direct iso-cost delta at 0.80F/0.70F etc.
            bf_at = interp_bpb_at_x(b4["curve"], "cum_flops", r["cum_flops"])
            bw_at = interp_bpb_at_x(b4["curve"], "cum_wallclock_sec", r["cum_wallclock_sec"])
            mf_at = interp_bpb_at_x(m4["curve"], "cum_flops", r["cum_flops"])
            mw_at = interp_bpb_at_x(m4["curve"], "cum_wallclock_sec", r["cum_wallclock_sec"])
            if bf_at is not None:
                print(f"    -> Matched-FLOP vs BF16 @ {r['cum_flops']/1e15:.2f}P = {(r['final_val_bpb']-bf_at)*1000:+.1f} mBPB (BF16={bf_at:.4f})")
            if bw_at is not None:
                print(f"    -> Matched-WC   vs BF16 @ {r['cum_wallclock_sec']:.1f}s = {(r['final_val_bpb']-bw_at)*1000:+.1f} mBPB (BF16={bw_at:.4f})")
            if mf_at is not None:
                print(f"    -> Matched-FLOP vs MX8  @ {r['cum_flops']/1e15:.2f}P = {(r['final_val_bpb']-mf_at)*1000:+.1f} mBPB (MX8={mf_at:.4f})")
            if mw_at is not None:
                print(f"    -> Matched-WC   vs MX8  @ {r['cum_wallclock_sec']:.1f}s = {(r['final_val_bpb']-mw_at)*1000:+.1f} mBPB (MX8={mw_at:.4f})")
            # Peak-LR (80%) fair check (immune to WSD cooldown distortion!)
            if len(r.get("curve", [])) >= 8 and len(b4.get("curve", [])) >= 8:
                r80 = r["curve"][7]
                bf80 = interp_bpb_at_x(b4["curve"][:8], "cum_flops", r80["cum_flops"])
                mw80 = interp_bpb_at_x(m4["curve"][:8], "cum_wallclock_sec", r80["cum_wallclock_sec"])
                def _cost_for_bpb(cc, xk, tb):
                    pts = sorted([(float(p[xk]), float(p["val_bpb"])) for p in cc])
                    if tb < pts[-1][1] or tb > pts[0][1]:
                        return None
                    for ii in range(len(pts) - 1):
                        x0, y0 = pts[ii]; x1, y1 = pts[ii + 1]
                        if y1 <= tb <= y0:
                            f = (y0 - tb) / max(1e-12, y0 - y1)
                            return math.exp(math.log(x0) + f * (math.log(x1) - math.log(x0)))
                    return None
                def _m80(bc):
                    b80c, c80c = bc[:8], r["curve"][:8]
                    cf = _cost_for_bpb(c80c, "cum_flops", b80c[-1]["val_bpb"])
                    cw = _cost_for_bpb(c80c, "cum_wallclock_sec", b80c[-1]["val_bpb"])
                    mf = (b80c[-1]["cum_flops"] / cf) if cf else ((_cost_for_bpb(b80c, "cum_flops", c80c[-1]["val_bpb"]) or 0) / c80c[-1]["cum_flops"])
                    mw = (b80c[-1]["cum_wallclock_sec"] / cw) if cw else ((_cost_for_bpb(b80c, "cum_wallclock_sec", c80c[-1]["val_bpb"]) or 0) / c80c[-1]["cum_wallclock_sec"])
                    return mf, mw
                bmf, bmw = _m80(b4["curve"])
                mmf, mmw = _m80(m4["curve"])
                print(f"    -> Peak-LR (80%) unconfounded: vsB(MF={bmf:.3f}x MWC={bmw:.3f}x) | vsM(MF={mmf:.3f}x MWC={mmw:.3f}x) | 80%={r80['val_bpb']:.4f} tok={r80['tokens']/1e6:.2f}M")
                if bf80 is not None:
                    print(f"    -> Peak-LR (80%) vs BF16 @ {r80['cum_flops']/1e15:.2f}P = {(r80['val_bpb']-bf80)*1000:+.1f} mBPB (BF16={bf80:.4f})")
                if mw80 is not None:
                    print(f"    -> Peak-LR (80%) vs MX8  @ {r80['cum_wallclock_sec']:.1f}s = {(r80['val_bpb']-mw80)*1000:+.1f} mBPB (MX8={mw80:.4f})")

    p7 = D / "results_round7.json"
    if p7.exists():
        print("\n=== Round 7 SyncSplit (26.21M, 4.02P, B=16x2=32) ===")
        for r in json.loads(p7.read_text()):
            print(
                f"  {r['name']:28s} bpb={r['final_val_bpb']:.4f} (dB={(r['final_val_bpb']-b5['final_val_bpb'])*1000:+.1f}m) "
                f"| b/f_F={r['bwd_flops_over_fwd_flops_avg']:.3f}x b/f_ms={r['bwd_ms_over_fwd_ms_avg']:.3f}x "
                f"fwd={r['fwd_ms']:.2f} bwd={r['bwd_ms']:.2f} opt={r['opt_ms']:.2f} tot={r['total_ms']:.2f}ms "
                f"VRAM={r['peak_vram_mb']:.0f}MB tok={r['tokens_seen']/1e6:.2f}M"
            )

    pw = D / "results_round10_wide.json"
    if pw.exists():
        wrows = json.loads(pw.read_text())
        wby = {r["name"]: r for r in wrows}
        print("\n=== Wide LLM Scale Confirmation (results_round10_wide.json) ===")
        print(f"  {'Name':39s} {'b/f_F':>6s} {'b/f_ms':>6s} {'vsBf':>6s} {'fwd':>5s} {'bwd':>5s} {'opt':>5s} {'tot':>5s} {'spB':>5s} {'spM':>5s} {'VRAM':>5s} {'dVRAM':>6s} {'nnz%':>5s} {'hits':>4s}")
        for r in wrows:
            pref = r["name"].split("_")[0] + "_" + r["name"].split("_")[1]
            wb = wby[f"{pref}_compiled_bf16"]
            wm = wby[f"{pref}_mxfp8all_fused"]
            tot = r.get("total_ms", r["fwd_plus_bwd_ms"])
            print(
                f"  {r['name']:39s} {r['bwd_flops_over_fwd_flops']:5.3f}x {r['bwd_ms_over_fwd_ms']:5.3f}x "
                f"{r['bwd_ms']/wb['fwd_ms']:5.3f}x {r['fwd_ms']:5.2f} {r['bwd_ms']:5.2f} {r.get('opt_ms',0):5.2f} {tot:5.2f} "
                f"{wb['total_ms']/tot:4.2f}x {wm['total_ms']/tot:4.2f}x {r['peak_vram_mb']:5.0f} "
                f"{r['peak_vram_mb']-wb['peak_vram_mb']:+5.0f} {r.get('avg_nnz_pct',0):5.2f} {r.get('csc_hits',0):4d}"
            )


if __name__ == "__main__":
    main()
