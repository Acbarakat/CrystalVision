-- PuPu (4-128C, Summon): EX BURST Discard 1 card. Then, draw 2 cards.
return {
    on_play = function(ctx)
        ctx:discard_card_mandatory()
        ctx:draw(2)
    end,
}
