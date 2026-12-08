-- Ramuh: EX Burst Summon effect deals 5000 to an active Forward.
return { on_play = function(ctx) local t = ctx:choose_forward_filtered("all", nil, "active"); if t then t:deal_damage(5000) end end }
