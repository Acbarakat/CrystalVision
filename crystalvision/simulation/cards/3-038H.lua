-- Xezat (3-038H): First Strike
-- If you control [Card Name (Galuf)] or [Card Name (Kelger)] or [Card Name
-- (Dorgann)], Xezat gains +1000 power and Brave.
return {
    power_grants = { { amount = 1000, scale = "self", control_name = "Galuf|Kelger|Dorgann" } },
    conditional_keywords = { { keyword = "Brave", control_name = "Galuf|Kelger|Dorgann" } },
}
