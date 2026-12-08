-- Zalbaag: break a Forward costing exactly 2.
return { on_enter = function(ctx) local t = ctx:choose_forward_cost("all", 2, 2); if t then t:destroy() end end }
