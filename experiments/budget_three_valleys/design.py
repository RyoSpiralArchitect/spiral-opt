"""Prospective panel registration and decision criteria."""
PANELS = {
    "familiar-a": (1310720, 202612050801),
    "familiar-b": (1310720, 202612050802),
    "affine-a": (262144, 202612050803),
    "affine-b": (262144, 202612050804),
    "smooth-a": (262144, 202612050805),
    "smooth-b": (262144, 202612050806),
}
ROLES = ("t2", "t4", "parent", "v", "height", "three", "budget")
HARM_MARGIN = 0.0001
ROUTES_TAG = b"spiral-opt/budget-three-valleys/routes/v1\0"


def checks(domain, groups, harm):
    def low(group, target, ref):
        return groups[group][target]["against"][ref]["ci99"][0]

    if domain == "smooth":
        result = {"strict_improves_over_all_budget_three": low("all", "strict", "three") > 0}
        for target in ("strict", "coarse"):
            result[target+"_512_net_vs_height_nonnegative"] = groups["512"][target]["against"]["height"]["net"] >= 0
            result[target+"_512_harm_upper_below_margin"] = harm[target]["upper99"] < HARM_MARGIN
        return result
    result = {
        "coarse_net_vs_t2_positive": groups["all"]["coarse"]["against"]["t2"]["net"] > 0,
        "coarse_vs_height_within_margin": low("all", "coarse", "height") > -HARM_MARGIN,
    }
    if domain == "familiar":
        result.update(strict_vs_height_positive=low("all", "strict", "height") > 0,
                      strict_512_vs_height_positive=low("512", "strict", "height") > 0,
                      strict_vs_v_positive=low("all","strict","v") > 0,
                      strict_vs_parent_nonnegative=low("all","strict","parent") >= 0,
                      coarse_vs_parent_within_margin=low("all","coarse","parent") > -HARM_MARGIN)
    else:
        result.update(cusp_strict_vs_parent_positive=low("cusp","strict","parent") > 0,
                      cusp_strict_vs_t4_positive=low("cusp","strict","t4") > 0,
                      cusp_retains_99pct_v=groups["cusp"]["strict"]["retention"]["ci99"][0] >= 0,
                      strict_vs_t4_positive=low("all","strict","t4") > 0,
                      coarse_vs_v_within_margin=low("all","coarse","v") > -HARM_MARGIN)
    return result
