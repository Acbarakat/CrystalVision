-- Merlwyb (Backup): EX BURST When Merlwyb enters the field, draw 2 cards then
-- discard 1 card from your hand.
local function draw_discard(ctx)
    ctx:draw(2)
    ctx:discard_from_hand("mine", 1)
end
return { on_enter = draw_discard, on_ex_burst = draw_discard }
