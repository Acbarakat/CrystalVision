-- Yang (cost 5): For each [Card Name (Monk)] and [Job (Monk)] other than Yang
-- you control, Yang gains +1000 power. If the power of Yang is 10000 or more,
-- Yang gains Brave.
return {
    power_grants = {
        {
            amount = 1000,
            scale = "count",
            count = { kind = "Character", name = "Monk", job = "Monk", exclude_self = true },
        },
    },
    conditional_keywords = { { keyword = "Brave", min_power = 10000 } },
}
