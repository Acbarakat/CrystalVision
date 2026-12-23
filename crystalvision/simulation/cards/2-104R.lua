-- Kain (cost 4): If you control [Card Name (Rosa)], Kain gains +2000 power,
-- Haste and First Strike. The [Job (Dragoon)] and [Card Name (Dragoon)]
-- Forwards other than Kain you control gain +2000 power.
return {
    power_grants = {
        { amount = 2000, scale = "self", control_name = "Rosa" },
        { amount = 2000, job = "Dragoon", card_name = "Dragoon", exclude_self = true },
    },
    conditional_keywords = {
        { keyword = "Haste", control_name = "Rosa" },
        { keyword = "First Strike", control_name = "Rosa" },
    },
}
