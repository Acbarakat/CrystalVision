-- Odin (Summon): choose 1 Forward. Break it.
-- EX Burst: the engine resolves a Summon's EX Burst through on_play.
return {
    on_play = function(ctx)
        local target = ctx:choose_forward()
        if target then target:destroy() end
    end,
}
