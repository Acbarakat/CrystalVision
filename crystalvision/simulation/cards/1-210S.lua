-- Lightning (XIII): cheaper per XIII Forward, Haste, attack dulls a Forward.
return {
    keywords = { "Haste" },
    cost_reduction_per_category = { category = "XIII", amount = 1 },
    on_damage_opponent = function(ctx) local t = ctx:choose_opponent_forward(); if t then t:dull() end end
}
