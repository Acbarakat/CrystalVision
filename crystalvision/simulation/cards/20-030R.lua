-- Setzer (20-030R): The [Category (VI)] Forwards you control can form a party
-- with Forwards of any Element.
-- When 2 or more [Category (VI)] Forwards you control form a party and attack,
-- choose 1 Character. Dull it and Freeze it.
-- BLOCKED (not scripted): "The [Category (VI)] Forwards you control can form a
-- party with Forwards of any Element." (party_any_element cannot be limited to
-- a Category)
return {
    global_attack = true,
    on_attack = function(ctx)
        if not ctx:is_party_attack() then return end
        local party = {}
        for _, member in ipairs(ctx:party_members()) do
            if ctx:count_cards({ member:card() }, { category = "VI" }) == 1 then
                party[#party + 1] = member
            end
        end
        -- Each member raises an attack event; act on the first VI member only.
        if #party < 2 or not party[1]:same_as(ctx:attacked_forward()) then return end
        local target = ctx:choose_target({ kind = "Character" })
        if target then
            target:dull()
            target:freeze()
        end
    end,
}
