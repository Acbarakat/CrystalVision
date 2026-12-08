-- Seymour: break a Forward costing 3 or less.
return { on_enter = function(ctx) local t = ctx:choose_forward_filtered("all", 3); if t then t:destroy() end end }
