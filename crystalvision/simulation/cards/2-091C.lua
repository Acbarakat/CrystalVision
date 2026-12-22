-- Yang (cost 2): If you control a [Card Name (Monk)] or a [Job (Monk)] other
-- than Yang, then Yang gains +2000 power and Brave.
local OTHER_MONK = { kind = "Character", name = "Monk", job = "Monk", exclude_self = true }

return {
    power_grants = { { amount = 2000, scale = "self", require = OTHER_MONK } },
    conditional_keywords = { { keyword = "Brave", require = OTHER_MONK } },
}
