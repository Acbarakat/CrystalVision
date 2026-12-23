-- Drace: If you control [Card Name (Larsa)], the cost to play Drace onto the
-- field is reduced by 2 (it cannot become 0). If you control
-- [Card Name (Larsa)], Drace gains +2000 power and First Strike.
return {
    cost_reduction = { control_name = "Larsa", amount = 2, floor = 1 },
    power_grants = { { amount = 2000, scale = "self", control_name = "Larsa" } },
    conditional_keywords = { { keyword = "First Strike", control_name = "Larsa" } },
}
