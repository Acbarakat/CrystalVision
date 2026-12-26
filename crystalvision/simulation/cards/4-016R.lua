-- Bahamut (4-016R, Summon): Choose 1 Forward. Deal it 8000 damage. If it is
-- put from the field into the Break Zone this turn, remove it from the game
-- instead.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if not target then return end
        target:remove_instead_of_break_zone()
        target:deal_damage(8000)
    end,
}
