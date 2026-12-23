-- WRO Member (3-084C): If you control 2 or more [Card Name (WRO Member)],
-- WRO Member gains +1000 power and Brave.
local TWO_MEMBERS = { scope = "mine", name = "WRO Member", min = 2 }
return {
    power_grants = { { amount = 1000, scale = "self", condition = TWO_MEMBERS } },
    conditional_keywords = { { keyword = "Brave", condition = TWO_MEMBERS } },
}
