-- Cuchulainn, the Impure (Summon): EX BURST Choose 1 Forward opponent
-- controls. It loses 1000 power for each dull Character opponent controls
-- until the end of the turn. Draw 1 card.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then
            local dull = ctx:all_matching({
                kind = "Character", scope = "opponent", dull = true,
            })
            target:gain_power(-1000 * #dull)
        end
        ctx:draw(1)
    end,
}
