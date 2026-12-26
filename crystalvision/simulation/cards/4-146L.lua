-- Terra (4-146L): When Terra enters the field, you may search for 1 Summon of
-- cost 5 or less and add it to your hand.
-- Riot Blade 《S》《2》《ダル》: Choose 1 Forward. Deal it 6000 damage. Search for 1
-- Summon and add it to your hand.
local function find(ctx, spec)
    local card = ctx:search(spec)
    if card then ctx:add_to_hand(card) end
end

return {
    on_enter = function(ctx)
        if ctx:may() then find(ctx, { kind = "Summon", max_cost = 5 }) end
    end,
    activated = {
        cp_cost = { "any", "any" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if not target then return end
            target:deal_damage(6000)
            find(ctx, { kind = "Summon" })
        end,
    },
}
