-- Lightning (4-115L): Haste (printed). When Lightning enters the field or
-- attacks, choose 1 Forward opponent controls. If you control a [Category
-- (XIII)] Character other than Lightning, dull it.
-- Discard 1 [Card Name (Lightning)]: Remove Lightning from the game. Then,
-- play Lightning onto the field dull.
local function stun(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
    if target and ctx:condition({ scope = "mine", category = "XIII", exclude_self = true, min = 1 }) then
        target:dull()
    end
end

return {
    on_enter = stun,
    on_attack = stun,
    activated = {
        discard_cost = "Lightning",
        on_resolve = function(ctx)
            local source = ctx:source()
            if not source or not source:is_on_field() then return end
            local card = source:card()
            source:remove_from_game()
            ctx:play_card(card, true)
        end,
    },
}
