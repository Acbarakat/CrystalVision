-- Chemist: When Chemist enters the field, choose 1 Forward. Dull it.
return {
    on_enter = function(ctx)
        local target = ctx:choose_forward()
        if target then target:dull() end
    end,
}
