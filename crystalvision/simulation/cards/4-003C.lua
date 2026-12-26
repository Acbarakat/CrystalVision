-- Ifrit (4-003C, Summon): EX BURST Choose 1 Forward. Deal it 4000 damage. If
-- you control 5 or more Fire Characters, deal it 7000 damage instead.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if not target then return end
        local amount = 4000
        if ctx:condition({ scope = "mine", element = "Fire", min = 5 }) then amount = 7000 end
        target:deal_damage(amount)
    end,
}
