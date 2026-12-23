-- Ifrit (3-002R, Summon): EX BURST Choose 1 Forward. Deal it 7000 damage.
-- If you control a [Job (Class Zero Cadet)] Forward, deal it 8000 damage
-- instead.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if not target then return end
        if ctx:condition({ kind = "Forward", scope = "mine", job = "Class Zero Cadet", min = 1 }) then
            target:deal_damage(8000)
        else
            target:deal_damage(7000)
        end
    end,
}
