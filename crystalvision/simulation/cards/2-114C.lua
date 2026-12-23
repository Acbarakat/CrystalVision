-- Ninja (Lightning): 《Lightning》《Lightning》: Break Ninja as well as the
-- Forward that blocks or is blocked by Ninja. Blocking a party, every party
-- member is blocked by Ninja and breaks (FAQ 17-068R analogue); attacking in a
-- party, only the blocker. Outside a battle only Ninja breaks, and nothing
-- happens if Ninja has left the field before it resolves.
return {
    activated = {
        cp_cost = { "Lightning", "Lightning" },
        on_resolve = function(ctx)
            local ninja = ctx:source()
            if ninja == nil or not ninja:is_on_field() then return end
            local others = {}
            if ctx:source_is_blocker() then
                others = ctx:party_members()
            elseif ctx:source_is_attacker() then
                local blocker = ctx:blocking_forward()
                if blocker then others = { blocker } end
            end
            ninja:destroy()
            for _, other in ipairs(others) do
                other:destroy()
            end
        end,
    },
}
