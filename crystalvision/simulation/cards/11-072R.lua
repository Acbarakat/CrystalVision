-- Tyro (11-072R): EX BURST When Tyro enters the field, you may search for 1
-- Forward and add it to your hand.
-- If Tyro is on the field, Tyro can produce CP of any Element.
-- Damage 5 -- 《ダル》: Choose 1 Forward. It gains +2000 power until the end of
-- the turn.
local FORWARD = { kind = "Forward" }
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ kind = "Forward" })
    if card then ctx:add_to_hand(card) end
end
return {
    on_enter = find,
    on_ex_burst = find,
    backup_any_element = true,
    activated = {
        dull_source = true,
        min_controller_damage = 5,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:gain_power(2000) end
        end,
    },
}
