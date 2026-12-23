-- Cyclops (Summon): EX BURST All Forwards opponent controls lose 3000 power
-- until the end of the turn.
return {
    on_play = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            forward:gain_power(-3000)
        end
    end,
}
