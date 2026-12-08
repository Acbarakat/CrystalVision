-- Magus: deal 5000 damage to a Forward.
return { on_enter = function(ctx) local t = ctx:choose_forward(); if t then t:deal_damage(5000) end end }
