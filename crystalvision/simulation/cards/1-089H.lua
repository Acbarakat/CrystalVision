-- Rikku: 《Wind》《Dull》: Your opponent puts 1 card from the top of his/her
-- deck into the Break Zone.
-- Mug 《S》《Wind》《Dull》: Your opponent puts the top 2 cards of his/her deck
-- into the Break Zone. You draw 1 card.
return {
    activated = {
        cp_cost = { "Wind" },
        dull_source = true,
        on_resolve = function(ctx)
            ctx:mill("opponent", 1)
        end,
    },
    activated2 = {
        cp_cost = { "Wind" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            ctx:mill("opponent", 2)
            ctx:draw_cards("mine", 1)
        end,
    },
}
