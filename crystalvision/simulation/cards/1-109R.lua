return { on_enter = function(ctx) ctx:return_forward_from_each_break_zone() end,
    on_ex_burst = function(ctx) ctx:return_forward_from_each_break_zone() end }
