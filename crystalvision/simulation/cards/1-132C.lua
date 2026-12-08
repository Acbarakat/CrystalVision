-- Cait Sith: EX Burst and entry ability dull an opponent's Forward.
return { on_enter = function(ctx) local t = ctx:choose_opponent_forward(); if t then t:dull() end end,
    on_ex_burst = function(ctx) local t = ctx:choose_opponent_forward(); if t then t:dull() end end }
