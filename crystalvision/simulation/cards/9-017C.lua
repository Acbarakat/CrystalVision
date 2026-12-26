-- Belias (9-017C): EX BURST Choose 1 Forward. Until the end of the turn, it
-- gains +1000 power and First Strike. Draw 1 card. If you have received 4
-- points of damage or more, it also gains Haste until the end of the turn.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if not target then return end
        target:gain_power(1000)
        target:grant_keyword("First Strike")
        ctx:draw(1)
        if ctx:controller_damage() >= 4 then target:grant_keyword("Haste") end
    end,
}
