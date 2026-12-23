-- Leviathan (Summon): EX BURST All Water Forwards gain +2000 power until the
-- end of the turn.
return {
    on_play = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", element = "Water" })) do
            forward:gain_power(2000)
        end
    end,
}
