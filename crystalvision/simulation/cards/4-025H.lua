-- Umaro (4-025H): EX BURST When Umaro enters the field, you may search for 1
-- Monster and add it to your hand.
-- Umaro must attack once per turn if possible.
-- Bodyslam 《S》《ダル》: Choose 1 Forward. Deal it 7000 damage.
local function find_monster(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ kind = "Monster" })
    if card then ctx:add_to_hand(card) end
end

return {
    must_attack = true,
    on_enter = find_monster,
    on_ex_burst = find_monster,
    activated = {
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(7000) end
        end,
    },
}
