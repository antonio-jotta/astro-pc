"""Within-seed decomposition of context returns and pixelation accuracy."""

import math
import statistics as st

from reproduction.experiments.records import CONTEXTS

SCHEDULE = CONTEXTS * 3
VISITS = ("return_previous_end", "return_before", "return_after", "change_between_visits",
          "pixel_post", "pixel_next")
PIXEL = (3, 4, 5, 8, 9, 10, 13, 14, 15)


def require(condition,*context):
    if not condition:
        raise ValueError(context)

def endpoints(a, s, m, metrics):
    def at(b,c):
        return a[s,m,b,c]
    def peak(b,c):
        return max(at(i,c) for i in range(b+1))
    mean=st.fmean
    switches=range(1,15)  # blocks 2 to 15 inclusive
    off=[(b,c) for b in switches for c in CONTEXTS if c!=SCHEDULE[b]]
    y={}
    for prefix,blocks in [("incoming",switches),("return",range(5,15))]:
        y[prefix+"_before"] = mean(at(b-1,SCHEDULE[b]) for b in blocks)
        y[prefix+"_after"] = mean(at(b,SCHEDULE[b]) for b in blocks)
        y[prefix+"_change"] = y[prefix+"_after"]-y[prefix+"_before"]
    # Previous visit ends at block b-5. Four other contexts intervene.
    y["return_previous_end"] = mean(at(b-5,SCHEDULE[b]) for b in range(5,15))
    y["return_drop"] = y["return_previous_end"]-y["return_before"]
    y["other_before"] = mean(at(b-1,c) for b,c in off)
    y["other_after"] = mean(at(b,c) for b,c in off)
    y["other_drop"] = y["other_before"]-y["other_after"]
    y["other_running_best"] = mean(peak(b,c) for b,c in off)
    y["other_forgetting"] = y["other_running_best"]-y["other_after"]
    y["mean_peak"] = mean(peak(14,c) for c in CONTEXTS)
    y["first_block_mean"] = mean(at(0,c) for c in CONTEXTS)
    y["final"] = mean(at(14,c) for c in CONTEXTS)
    y["final_pixel"] = at(14,"pixelation")
    y["forgetting"] = y["mean_peak"]-y["final"]
    # Context-specific descriptive checks. All models were trained on the complete sequence.
    for label,idx in [("pixel",[3,8,13]),("other_11",[b for b in switches if SCHEDULE[b]!="pixelation"])]:
        y[label+"_pre"] = mean(at(b-1,SCHEDULE[b]) for b in idx)
        y[label+"_post"] = mean(at(b,SCHEDULE[b]) for b in idx)
        y[label+"_increment"] = y[label+"_post"]-y[label+"_pre"]
    for b in range(15):
        y[f"pixel_block_{b+1}"] = at(b,"pixelation")
    y["pixel_next"] = mean(at(b,"pixelation") for b in [4,9,14])
    y["pixel_fall"] = y["pixel_post"]-y["pixel_next"]
    y["other4_forgetting"] = mean(peak(14,c)-at(14,c) for c in CONTEXTS if c!="pixelation")
    require(abs(14*y["incoming_change"]-3*y["pixel_increment"]-11*y["other_11_increment"])<1e-10,s,m)
    # Averages of the transition gains and other-context drops are linked by telescoping.
    require(abs(14*(y["incoming_change"]-4*y["other_drop"])-5*(y["final"]-y["first_block_mean"]))<1e-10,s,m)
    for c in CONTEXTS:
        y["peak_"+c] = peak(14,c)
        y["end_"+c] = at(14,c)
        y["forgetting_"+c] = peak(14,c)-at(14,c)
    require(abs(5*y["forgetting"]-4*y["other4_forgetting"]-y["forgetting_pixelation"])<1e-10,s,m)
    y["change_between_visits"] = -y["return_drop"]
    for key, name in (("other_drop", "mean_other_context_drop_pp"),
                      ("other_forgetting", "mean_off_context_event_forgetting_pp"),
                      ("incoming_change", "mean_entered_context_change_pp"),
                      ("forgetting", "mean_final_forgetting_pp")):
        require(abs(y[key] - metrics[name]) < 1e-10, s, m, key)
    keys = ("mean_peak", "other_running_best", "other_after", "other4_forgetting",
            "pixel_increment", "other_11_increment", *VISITS,
            *(f"pixel_block_{b}" for b in PIXEL),
            *(f"{field}_{c}" for c in CONTEXTS for field in ("peak", "forgetting")))
    return {**metrics, **{k: y[k] for k in keys}}

def paired(t, vals, seeds, m, k, critical):
    """Compare within-run visit differences across matched seeds."""
    n = len(seeds)
    x,z = [[vals[s,method][k] for s in seeds] for method in ("Astro-PC",m)]
    d = [u-v for u,v in zip(x,z)]
    diff = st.fmean(d)
    radius = critical*st.stdev(d)/math.sqrt(n)
    row = dict(protocol=t,n=n,comparator=m,metric=k,astro=st.fmean(x),reference=st.fmean(z),
               delta=diff,lo=diff-radius,hi=diff+radius,
               positive=sum(v>1e-10 for v in d),negative=sum(v < -1e-10 for v in d))
    row["r"] = st.correlation(x, z) if len(set(x)) > 1 and len(set(z)) > 1 else ""
    return row
