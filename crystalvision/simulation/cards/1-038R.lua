-- Shiva: dull and Freeze one Forward.
return {
    on_play = function(ctx)
        local target = ctx:choose_forward()
        if target then
            target:dull()
            target:freeze()
        end
    end,
}
