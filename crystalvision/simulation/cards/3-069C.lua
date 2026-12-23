-- Yuffie (3-069C): If you control [Card Name (Vincent)], the cost for
-- playing Yuffie onto the field becomes 0.
-- The [Card Name (Vincent)] you control gains +1000 power and Brave.
return {
    cost_reduction = { set_to = 0, control_name = "Vincent" },
    power_grants = { { amount = 1000, card_name = "Vincent" } },
    static_grants = { { keyword = "Brave", card_name = "Vincent" } },
}
