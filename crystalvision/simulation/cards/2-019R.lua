-- Belias, the Gigas (Summon): EX BURST Choose 1 Forward. Until the end of the
-- turn, it gains +1000 power, Haste and First Strike. Draw 1 card.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if target then
            target:gain_power(1000)
            target:grant_keyword("Haste")
            target:grant_keyword("First Strike")
        end
        ctx:draw(1)
    end,
}
