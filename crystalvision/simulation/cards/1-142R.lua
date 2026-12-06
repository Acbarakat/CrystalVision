-- Lightning: Haste; when it enters the field, dull 1 Forward an opponent controls.
return {
    keywords = { "Haste" },
    on_enter = function(ctx)
        local target = ctx:choose_opponent_forward()
        if target then target:dull() end
    end,
}
