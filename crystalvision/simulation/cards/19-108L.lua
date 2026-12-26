-- Zidane (19-108L): Haste
-- Zidane cannot be blocked by a Forward of cost 3 or more.
-- When Zidane enters the field or attacks, your opponent reveals their hand.
-- You may select 1 card from their hand. If you do so, remove it from the game
-- and your opponent draws 1 card.
local function steal(ctx)
    ctx:look_at_hand("opponent")
    local cards = ctx:select_cards({ zone = "hand", scope = "opponent", up_to = true })
    if not cards[1] then return end
    ctx:remove_card_from_game(cards[1])
    ctx:draw_cards("opponent", 1)
end
return { keywords = { "Haste" }, on_enter = steal, on_attack = steal }
