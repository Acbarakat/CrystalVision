-- Chocobo: Haste. When Chocobo forms a party and attacks, Chocobo and all the
-- Forwards forming a party with it gain +3000 power until end of turn.
return {
    keywords = { "Haste" },
    on_attack = function(ctx)
        if not ctx:is_party_attack() then return end
        for _, member in ipairs(ctx:party_members()) do member:gain_power(3000) end
    end,
}
