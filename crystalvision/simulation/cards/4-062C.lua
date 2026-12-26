-- Chocobo (4-062C): When Chocobo forms a party and attacks, Chocobo and all
-- the Forwards forming a party with it gain +3000 power until the end of the
-- turn.
return {
    on_attack = function(ctx)
        if not ctx:is_party_attack() then return end
        for _, member in ipairs(ctx:party_members()) do member:gain_power(3000) end
    end,
}
