-- Odin (3-102R, Summon): Choose 1 Forward. If it has 7000 power or less,
-- break it. If you control a [Job (Class Zero Cadet)] Forward, break it
-- regardless of its power instead.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if not target then return end
        local cadet = ctx:condition({ kind = "Forward", scope = "mine", job = "Class Zero Cadet", min = 1 })
        if cadet or target:power() <= 7000 then target:destroy() end
    end,
}
