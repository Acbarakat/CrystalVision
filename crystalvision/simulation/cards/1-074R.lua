-- Sylph: activate one Forward and boost your Forwards for the turn.
return {
    on_play = function(ctx)
        local target = ctx:choose_forward()
        if target then target:activate() end
        for _, forward in ipairs(ctx:forwards("mine")) do
            forward:gain_power(1000)
        end
    end,
}
