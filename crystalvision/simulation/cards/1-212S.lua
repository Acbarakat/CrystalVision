-- Shuyin: on entry and EX Burst, bounce an opposing Forward costing 3 or less.
return {
    on_enter = function(ctx)
        local target = ctx:choose_forward_filtered("opponent", 3)
        if target then target:return_to_hand() end
    end,
    on_ex_burst = function(ctx)
        local target = ctx:choose_forward_filtered("opponent", 3)
        if target then target:return_to_hand() end
    end,
}
