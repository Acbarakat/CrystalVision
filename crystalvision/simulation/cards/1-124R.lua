-- Odin (Summon): choose 1 Forward. Break it.
-- EX Burst is not modelled yet.
return {
    on_play = function(ctx)
        local target = ctx:choose_forward()
        if target then target:destroy() end
    end,
}
